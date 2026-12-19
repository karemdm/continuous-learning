"""Excluded images: they stay in the project, hidden from learning and measuring, and can be restored.

An excluded image keeps its place in its task and job, its file, labels, suggestions and embeddings, but every
reader that learns, measures, counts, queues or exports reads the project through ``ImageStore.active``, which
leaves it out; only the Excluded filter of Data (and Curation) lists it. The choice is stored in
``<project>/exclusions.json``::

    {"format_version": 1, "images": {"<id>": {"reason": "duplicate", "by": "human", "when": "<iso>",
                                              "role_before": "measure"}}}

``role_before`` is whether the image was taught or kept to measure when it was excluded (restoring never
changes a label, so the role comes back with the image). The file is written atomically and is not part of
the ``rev`` of any label file. An excluded image moved to the trash keeps its entry; deleting it for good
removes the entry (``discard``, a removal listener).
"""

import hashlib
import json
import threading
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

from continuous_learning.core.errors import AppError
from continuous_learning.core.storage import JsonObject, read_json, utc_now, write_json
from continuous_learning.data.media.side_files import refuse_unreadable
from continuous_learning.projects.projects import Projects

EXCLUSIONS_FILE = "exclusions.json"
FORMAT_VERSION = 1
REASONS = ("duplicate", "blurry", "unusable", "off_topic", "other")
OTHER = "other"


@dataclass(frozen=True)
class Exclusion:
    """Why and when an image was excluded.

    Attributes:
        reason: one of ``REASONS``.
        by: who excluded it (``human``, or the check that suggested it).
        when: ISO 8601 UTC.
        role_before: ``teach`` or ``measure`` (kept to measure) when it was excluded; None when unknown.
    """

    reason: str
    by: str
    when: str
    role_before: str | None = None

    def to_json(self) -> JsonObject:
        """Turn the entry into its JSON object.

        Returns:
            The object.
        """
        return {"reason": self.reason, "by": self.by, "when": self.when, "role_before": self.role_before}


def excluded_in(project_dir: Path) -> frozenset[str]:
    """Read the excluded ids of a project from its folder (for what only has the folder).

    Args:
        project_dir: the project folder.

    Returns:
        The ids; empty when there is no file or it cannot be read.
    """
    path = project_dir / EXCLUSIONS_FILE
    return frozenset(Exclusions._read(path)) if path.is_file() else frozenset()


def exclusion_fingerprint(excluded: Iterable[str]) -> str:
    """Fingerprint a set of excluded images: empty for none, so a project without exclusions stays as it was.

    Args:
        excluded: the excluded ids.

    Returns:
        The first 16 hex digits of the SHA-256 of the sorted ids, or an empty text for no ids.
    """
    ids = sorted(set(excluded))
    if not ids:
        return ""
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode("utf-8")).hexdigest()[:16]


class Exclusions:
    """The excluded images of every project of a workspace; thread-safe, one small file per project."""

    def __init__(self, projects: Projects) -> None:
        self.projects = projects
        self._guard = threading.Lock()
        self._cache: dict[str, tuple[tuple[int, int], dict[str, Exclusion]]] = {}

    def entries(self, project_id: str) -> dict[str, Exclusion]:
        """Read the excluded images of a project.

        Args:
            project_id: the project id.

        Returns:
            The entries by image id; empty when the project has no file or it cannot be read (an unreadable
            file hides nothing, so no image is lost to learning by a damaged file).
        """
        path = self._path(project_id)
        try:
            stat = path.stat()
        except OSError:
            return {}
        stamp = (stat.st_mtime_ns, stat.st_size)
        with self._guard:
            cached = self._cache.get(project_id)
            if cached is not None and cached[0] == stamp:
                return dict(cached[1])
        found = self._read(path)
        with self._guard:
            self._cache[project_id] = (stamp, found)
        return dict(found)

    def excluded_ids(self, project_id: str) -> frozenset[str]:
        """Give the ids of the excluded images of a project: the one rule every reader shares.

        Args:
            project_id: the project id.

        Returns:
            The ids.
        """
        return frozenset(self.entries(project_id))

    def exclude(
        self,
        project_id: str,
        image_ids: Iterable[str],
        reason: str = OTHER,
        by: str = "human",
        roles: Mapping[str, str | None] | None = None,
    ) -> list[str]:
        """Exclude images; one already excluded keeps its first entry.

        Args:
            project_id: the project id.
            image_ids: the ids; the caller keeps to ids the project lists.
            reason: one of ``REASONS``.
            by: who excluded them.
            roles: ``teach`` or ``measure`` by image id, recorded as ``role_before``.

        Returns:
            The ids that became excluded now.
        """
        stamp = utc_now()
        with self.projects.lock(project_id):
            current = self.entries(project_id)
            added = [key for key in dict.fromkeys(image_ids) if key not in current]
            for key in added:
                current[key] = Exclusion(reason, by, stamp, (roles or {}).get(key))
            if added:
                self._write(project_id, current)
            return added

    def restore(self, project_id: str, image_ids: Iterable[str]) -> list[str]:
        """Take images out of the exclusions.

        Args:
            project_id: the project id.
            image_ids: the ids.

        Returns:
            The ids that were excluded and are active again.
        """
        wanted = set(image_ids)
        with self.projects.lock(project_id):
            current = self.entries(project_id)
            back = [key for key in current if key in wanted]
            for key in back:
                del current[key]
            if back:
                self._write(project_id, current)
            return back

    def discard(self, project_id: str, image_ids: Iterable[str]) -> None:
        """Forget images that were deleted for good (the image store calls it as a removal listener).

        Args:
            project_id: the project id.
            image_ids: the ids; ids that are not excluded are ignored.
        """
        self.restore(project_id, image_ids)

    def _path(self, project_id: str) -> Path:
        """Give the file of a project.

        Args:
            project_id: the project id.

        Returns:
            ``<project>/exclusions.json``.
        """
        return self.projects.path_of(project_id) / EXCLUSIONS_FILE

    @staticmethod
    def _read(path: Path) -> dict[str, Exclusion]:
        """Read a file.

        Args:
            path: the file.

        Returns:
            The entries; empty when the file is damaged.
        """
        try:
            data = read_json(path, FORMAT_VERSION)
            return {
                str(key): Exclusion(
                    str(item["reason"]), str(item["by"]), str(item["when"]), item.get("role_before")
                )
                for key, item in data["images"].items()
            }
        except (AppError, KeyError, TypeError, AttributeError):
            return {}

    def _write(self, project_id: str, entries: Mapping[str, Exclusion]) -> None:
        """Write the file of a project; no entry removes it.

        Args:
            project_id: the project id.
            entries: the excluded images.

        Raises:
            DamagedFile: if the file on disk cannot be read (it is kept as it is).
            UnsupportedFormatVersion: if the file on disk was written by a newer version (it is kept).
        """
        path = self._path(project_id)
        refuse_unreadable(path, FORMAT_VERSION)
        if not entries:
            path.unlink(missing_ok=True)
            return
        images: JsonObject = {key: item.to_json() for key, item in entries.items()}
        write_json(path, {"format_version": FORMAT_VERSION, "images": images})
