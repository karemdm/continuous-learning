"""The small per-project side files (hidden images, tags, notes, marks, views, ignores), in one store.

These files hold what people wrote by hand. ``SideFile`` reads one with its ``format_version``, keeps it
in memory while the file on disk does not change, writes it atomically under the lock of the project and
forgets the images deleted for good. A damaged file, or one written by a newer version, is read as empty so
the pages still open; it is then never replaced or removed, or everything in it is lost.
"""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

from continuous_learning.core.errors import AppError
from continuous_learning.core.stamp_cache import StampCache, file_stamp
from continuous_learning.core.storage import JsonObject, read_json, write_json
from continuous_learning.projects.projects import Projects


def refuse_unreadable(path: Path, current_version: int) -> None:
    """Refuse to replace or remove a file that exists but cannot be read.

    Args:
        path: the file about to be written or removed.
        current_version: the ``format_version`` the store writes and understands.

    Raises:
        DamagedFile: if the file exists but is not a valid JSON object with a ``format_version``.
        UnsupportedFormatVersion: if the file was written by a newer version.
    """
    if path.is_file():
        read_json(path, current_version)


@dataclass(frozen=True)
class SideFormat[T]:
    """How one side file is named, read and written.

    Attributes:
        name: the file name in the project folder.
        version: the ``format_version`` written and understood.
        parse: turns the JSON object read into the value; any error makes the file read as empty.
        dump: turns the value into what is written besides ``format_version``; None removes the file.
        copy: gives a copy of a value the caller may change (the cached one is never handed out).
        empty: gives the value of a project without the file.
        forget: drops images deleted for good from a value; True when it changed.
    """

    name: str
    version: int
    parse: Callable[[JsonObject], T]
    dump: Callable[[T], JsonObject | None]
    copy: Callable[[T], T]
    empty: Callable[[], T]
    forget: Callable[[T, set[str]], bool]


class SideFile[T]:
    """One side file of every project of a workspace; thread-safe, cached while the file is unchanged."""

    def __init__(self, projects: Projects, spec: SideFormat[T]) -> None:
        self.projects = projects
        self.spec = spec
        self._cache: StampCache[str, T] = StampCache()

    def path(self, project_id: str) -> Path:
        """Give the file of a project.

        Args:
            project_id: the project id.

        Returns:
            ``<project>/<name>``.
        """
        return self.projects.path_of(project_id) / self.spec.name

    def load(self, project_id: str) -> T:
        """Read the value of a project, from the cache while the file is unchanged.

        Args:
            project_id: the project id.

        Returns:
            A copy the caller may change; empty when the project has no file or it cannot be read.
        """
        path = self.path(project_id)
        try:
            stat = path.stat()
        except OSError:
            return self.spec.empty()
        stamp = file_stamp(stat)
        cached = self._cache.get(project_id, stamp)
        if cached is None:
            token = self._cache.token()
            cached = self._read(path)
            self._cache.put_read(project_id, stamp, token, cached)
        return self.spec.copy(cached)

    def save(self, project_id: str, value: T) -> None:
        """Write the value of a project (the caller holds the lock of the project).

        Args:
            project_id: the project id.
            value: the value; one that dumps to None removes the file.

        Raises:
            DamagedFile: if the file on disk cannot be read (it is kept as it is).
            UnsupportedFormatVersion: if the file on disk was written by a newer version (it is kept).
        """
        path = self.path(project_id)
        refuse_unreadable(path, self.spec.version)
        data = self.spec.dump(value)
        try:
            if data is None:
                path.unlink(missing_ok=True)
            else:
                write_json(path, {"format_version": self.spec.version, **data})
        finally:
            self._cache.drop(project_id)

    def discard(self, project_id: str, image_ids: Iterable[str]) -> None:
        """Forget images deleted for good (the image store calls it as a removal listener).

        Args:
            project_id: the project id.
            image_ids: the ids; ids the file does not hold are ignored.
        """
        gone = set(image_ids)
        with self.projects.lock(project_id):
            value = self.load(project_id)
            if self.spec.forget(value, gone):
                self.save(project_id, value)

    def _read(self, path: Path) -> T:
        """Read a file.

        Args:
            path: the file.

        Returns:
            The value; empty when the file is damaged (a write then refuses to replace it).
        """
        return read_value(path, self.spec)


def read_value[T](path: Path, spec: SideFormat[T]) -> T:
    """Read a side file without a store (for what only has the project folder).

    Args:
        path: the file.
        spec: how the file is read.

    Returns:
        The value; empty when the file is missing, damaged or written by a newer version.
    """
    if not path.is_file():
        return spec.empty()
    try:
        return spec.parse(read_json(path, spec.version))
    except (AppError, KeyError, TypeError, AttributeError, ValueError):
        return spec.empty()


class SideStore[T]:
    """A store kept in one side file per project; it forgets the images deleted for good."""

    def __init__(self, projects: Projects, spec: SideFormat[T]) -> None:
        self.projects = projects
        self._file = SideFile(projects, spec)

    def discard(self, project_id: str, image_ids: Iterable[str]) -> None:
        """Forget images deleted for good (the image store calls it as a removal listener).

        Args:
            project_id: the project id.
            image_ids: the ids; ids the file does not hold are ignored.
        """
        self._file.discard(project_id, image_ids)
