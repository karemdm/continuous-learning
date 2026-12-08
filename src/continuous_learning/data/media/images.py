"""The images of the workspace: a content-addressed store, a per-project index and the import.

On disk (see ``docs/ARCHITECTURE.md``)::

    <workspace>/store/<id[:2]>/<id>.<ext>        the original, copied once per workspace
    <workspace>/store/masks/<id[:2]>/<id>.<ext>  a segmentation mask found next to an image, same idea
    <workspace>/cache/thumbs/<id[:2]>/<id>.webp  256 px thumbnail, disposable
    <workspace>/projects/<project>/images.json   the images of one project

The id is the first 16 hex digits of the SHA-256 of the bytes, so the same bytes under other names (or in
another project) are one stored file. The index of a project says which images it uses and keeps the file
names they came with: a second copy of an image becomes an alias (an extra name), not a new image.

An import (``Images.ingest``) takes a progress callback and a cancel check so a job queue can run it. It
writes the index in batches and always before it returns, and only lists an image after its original and
thumbnail are in place, so a cancel, a crash or a full disk leaves a consistent index.

A PNG or TIFF that is the segmentation mask of an image of the same import (see ``masks.py``) is not an image:
it is stored under ``store/masks`` and listed in the ``masks`` of the image it belongs to, ready for the
segmentation types, and it never reaches the grid. ``detect_masks=False`` imports everything as images.

Removing an image from a project only edits that project's index. The original stays in the store (another
project may use it); freeing unreferenced originals is the job of the garbage collection of the disk budget.
Deleting a task or a job (``remove(..., free=True)``) also frees the files of the images that no other project
lists (and no project in the trash): the original, the masks and the thumbnail, and the free listeners (the
embedding cache) are told, so what a delete leaves is only what something else still uses.
"""

import errno
import hashlib
import io
import os
import re
import shutil
import tempfile
import threading
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import BinaryIO

from continuous_learning.core.errors import (
    AppError,
    DamagedFile,
    DiskFull,
    FolderNotFound,
    FolderNotReadable,
    ImageNotFound,
    ImageRefused,
    ProjectBusy,
)
from continuous_learning.core.storage import JsonObject, read_json, replace_file, write_json
from continuous_learning.core.workspace import now_iso
from continuous_learning.data.media.masks import BMP_SUFFIX, Pairs, convert_bmp, find_pairs, read_mask
from continuous_learning.data.media.thumbnails import FORMATS, ImageInfo, read_image, thumb_name
from continuous_learning.projects.projects import TRASH_FOLDER, Projects

FORMAT_VERSION = 1
IMAGES_FILE = "images.json"
STORE_FOLDER = "store"
THUMBS_FOLDER = Path("cache") / "thumbs"
UPLOAD_FOLDER = "tmp"
EXTENSIONS: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")
MASKS_FOLDER = "masks"  # inside the store; the folders of the originals are hex, so never the same name
ID_LENGTH = 16
ID_PATTERN = re.compile(rf"^[0-9a-f]{{{ID_LENGTH}}}$")
CHUNK = 1024 * 1024  # bytes read at a time, so a huge file is never loaded whole
IN_MEMORY_MAX = 32 * 1024 * 1024  # a copy up to this size is also kept in memory to be decoded from there
BATCH = 32  # new images between two writes of the index (more for a big index, see ``batch_size``)
IMPORT_REASON = "import"
NAME_MAX = 255
SUFFIX = re.compile(r"^\.[a-z0-9]{1,8}$")

# (done, total) after each file
Progress = Callable[[int, int], None]
# True when the import should stop (checked before each file)
Cancelled = Callable[[], bool]
# Called with the report of an import while the project is still marked busy (the registration in a task).
Finished = Callable[["ImportReport"], None]
# (project id, removed image ids) after images left a project
RemovalListener = Callable[[str, list[str]], None]
# (freed image ids) after the files of images no project uses were deleted from the store
FreeListener = Callable[[list[str]], object]


@dataclass(frozen=True)
class MaskRef:
    """A segmentation mask kept for an image, as listed in the ``masks`` of its entry in ``images.json``.

    Attributes:
        id: first 16 hex digits of the SHA-256 of the mask file.
        ext: extension of the stored file (``.png`` or ``.tiff``).
        source: the full path (or upload name) the mask came from.
    """

    id: str
    ext: str
    source: str

    def to_json(self) -> JsonObject:
        """Turn the reference into its JSON object.

        Returns:
            The JSON object.
        """
        return {"id": self.id, "ext": self.ext, "source": self.source}

    @classmethod
    def from_json(cls, data: JsonObject) -> "MaskRef":
        """Build a reference from its JSON object.

        Args:
            data: the object.

        Returns:
            The reference.
        """
        return cls(id=str(data["id"]), ext=str(data["ext"]), source=str(data.get("source", "")))


@dataclass(frozen=True)
class ImageRecord:
    """An image of a project, as written in ``images.json``.

    Attributes:
        id: first 16 hex digits of the SHA-256 of the bytes.
        name: the file name it was first imported with.
        aliases: other file names the same bytes came with, in order of arrival.
        extension: extension of the stored original (the real format: ``.jpg``, ``.png``, ...).
        source: the full path (or upload name) of the first import.
        bytes: size of the file.
        width: width in pixels as displayed (EXIF orientation applied).
        height: height in pixels as displayed.
        added: import time, ISO 8601 UTC.
        group: the folder it was imported from; the images of a group are the candidates for near-duplicates.
        masks: the segmentation masks that came with it, in order of arrival (empty for most images).
    """

    id: str
    name: str
    aliases: tuple[str, ...]
    extension: str
    source: str
    bytes: int
    width: int
    height: int
    added: str
    group: str
    masks: tuple[MaskRef, ...] = ()

    def to_json(self) -> JsonObject:
        """Turn the record into its entry of ``images.json`` (the id is the key, not a field).

        Returns:
            The JSON object.
        """
        data: JsonObject = {
            "name": self.name,
            "aliases": list(self.aliases),
            "ext": self.extension,
            "source": self.source,
            "bytes": self.bytes,
            "w": self.width,
            "h": self.height,
            "added": self.added,
            "group": self.group,
        }
        if self.masks:
            data["masks"] = [mask.to_json() for mask in self.masks]
        return data

    @classmethod
    def from_json(cls, image_id: str, data: JsonObject) -> "ImageRecord":
        """Build a record from its entry of ``images.json``.

        Args:
            image_id: the key of the entry.
            data: the entry.

        Returns:
            The record.
        """
        return cls(
            id=image_id,
            name=str(data["name"]),
            aliases=tuple(str(name) for name in data.get("aliases", [])),
            extension=str(data["ext"]),
            source=str(data.get("source", "")),
            bytes=int(data["bytes"]),
            width=int(data["w"]),
            height=int(data["h"]),
            added=str(data["added"]),
            group=str(data.get("group", "")),
            masks=tuple(MaskRef.from_json(mask) for mask in data.get("masks", [])),
        )


@dataclass(frozen=True)
class Candidate:
    """A file to import.

    Attributes:
        path: where to read the bytes.
        name: the file name to record.
        group: the import folder to record.
        source: what to record as the origin (an upload has no path of its own); empty means ``path``.
        folder: the folder the file had inside an upload (the browser's relative path), used only to pair
            masks with images; empty means ``group``.
    """

    path: Path
    name: str
    group: str
    source: str = ""
    folder: str = ""


@dataclass(frozen=True)
class Collected:
    """The files found for an import.

    Attributes:
        candidates: the files to try, in a stable order.
        ignored: files inside folders that are not images (by extension) and were left alone.
    """

    candidates: list[Candidate]
    ignored: int


@dataclass(frozen=True)
class Spooled:
    """Uploaded files copied to disk, waiting for the import.

    Attributes:
        folder: the temporary folder that holds them; remove it when the import is over.
        candidates: the files to import.
    """

    folder: Path
    candidates: list[Candidate]


@dataclass(frozen=True)
class Added:
    """An image new to the project.

    Attributes:
        id: the image id.
        name: the file name it came with.
    """

    id: str
    name: str


@dataclass(frozen=True)
class Duplicate:
    """A file whose bytes are already in the project.

    Attributes:
        id: the id of the image it repeats.
        name: the file name it came with.
        alias: True when the name was new and was added to the image as an alias.
    """

    id: str
    name: str
    alias: bool


@dataclass(frozen=True)
class Refusal:
    """A file that was not imported.

    Attributes:
        name: the file name.
        code: the reason (``empty_file``, ``unsupported_type``, ``not_an_image``, ``corrupted_image``,
            ``truncated_image``, ``image_too_large`` or ``unreadable_file``); ``error.<code>`` is its text.
        params: values for the text of the code.
    """

    name: str
    code: str
    params: dict[str, str | int] = field(default_factory=dict)


@dataclass
class ImportReport:
    """What an import did.

    Attributes:
        added: new images.
        duplicates: files already in the project (aliases when the name was new).
        refused: files that could not be imported, each with a reason.
        ignored: files of other types found while walking folders.
        cancelled: True when the import stopped early because of the cancel check.
        masks: segmentation masks recognised and kept with their images (already kept ones included).
        masks_unsure: files that looked like a mask by name but not by content (or matched several images)
            and were imported as images instead.
        resolved: for each file that ended up as an image of the project (new or duplicate), the image id by
            the position of the file in the list given to ``ingest``; refused files and masks kept with their
            image are not in it.
        task: the task that got the added images, as the registration hook recorded it (``id``, ``name``,
            ``images`` and ``open``); None when there was none.
    """

    added: list[Added] = field(default_factory=list)
    duplicates: list[Duplicate] = field(default_factory=list)
    refused: list[Refusal] = field(default_factory=list)
    ignored: int = 0
    cancelled: bool = False
    masks: int = 0
    masks_unsure: int = 0
    resolved: dict[int, str] = field(default_factory=dict)
    task: JsonObject | None = None


@dataclass
class _Run:
    """The state of one import.

    Attributes:
        known: every image of the project as the index will be written.
        report: the report being built.
        dirty: files changed since the last write of the index (new images and new aliases).
    """

    known: dict[str, ImageRecord]
    report: ImportReport
    dirty: int = 0


def now_group() -> str:
    """Name the group of a browser upload, which has no folder.

    Returns:
        ``upload-`` and the local time to the second.
    """
    return "upload-" + datetime.now(UTC).strftime("%Y%m%dT%H%M%S")


def batch_size(known: int) -> int:
    """Tell how many changes may wait before the index is written again.

    A big index is large to rewrite, so it is written less often.

    Args:
        known: the number of images in the index.

    Returns:
        ``BATCH``, or 5% of the index when that is more.
    """
    return max(BATCH, known // 20)


def hash_file(path: Path) -> str:
    """Compute the image id of a file, reading it in chunks.

    Args:
        path: the file.

    Returns:
        The first 16 hex digits of the SHA-256 of its bytes.

    Raises:
        OSError: if the file cannot be read.
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()[:ID_LENGTH]


def clean_upload_name(name: str) -> str:
    r"""Reduce the name sent by a browser to a plain file name.

    Args:
        name: the name as sent (it may carry a folder, with ``/`` or ``\\``).

    Returns:
        The last part of the name, limited to 255 characters; ``image`` when nothing is left.
    """
    last = PureWindowsPath(PurePosixPath(name).name).name.strip()
    return last[-NAME_MAX:] if last else "image"


def upload_folder(path: str) -> str:
    r"""Reduce the relative path sent by a browser to the folder of the file, safe to compare.

    Args:
        path: the relative path as sent (``set/masks/a.png``, with ``/`` or ``\``); empty when none was sent.

    Returns:
        The folder with ``/``, without empty, ``.`` and ``..`` parts; empty for a loose file.
    """
    parts = [part for part in re.split(r"[\\/]+", path)[:-1] if part not in ("", ".", "..")]
    return "/".join(parts)


def collect(paths: Iterable[Path]) -> Collected:
    """Expand files and folders into the files to import.

    A folder is walked recursively in a stable order; hidden folders and macOS ``._`` files are skipped and a
    file of another type is only counted. A path given directly is always kept (it is refused with a reason if
    it is not a supported image).

    Args:
        paths: files and/or folders.

    Returns:
        The candidates and the number of files left out.
    """
    candidates: list[Candidate] = []
    ignored = 0
    for path in paths:
        if not path.is_dir():
            candidates.append(Candidate(path, path.name, str(path.parent)))
            continue
        for folder, subfolders, files in os.walk(path):
            subfolders[:] = sorted(name for name in subfolders if not name.startswith("."))
            for name in sorted(files):
                if name.startswith("._"):
                    continue
                if Path(name).suffix.lower() in EXTENSIONS:
                    candidates.append(Candidate(Path(folder) / name, name, folder))
                else:
                    ignored += 1
    return Collected(candidates, ignored)


def check_folder(path: str) -> Path:
    """Validate the folder given for an import.

    Args:
        path: the folder as typed (``~`` is expanded).

    Returns:
        The absolute folder.

    Raises:
        FolderNotFound: if it does not exist or is not a folder.
        FolderNotReadable: if it cannot be listed.
    """
    folder = Path(path).expanduser()
    if not folder.is_dir():
        raise FolderNotFound(path)
    try:
        with os.scandir(folder):
            pass
    except OSError as error:
        raise FolderNotReadable(path) from error
    return folder.resolve()


class Images:
    """The images of an open workspace: import, listing, removal and the files of the store.

    Attributes:
        projects: the projects of the workspace.
    """

    def __init__(self, projects: Projects) -> None:
        self.projects = projects
        self._guard = threading.Lock()
        self._active: set[str] = set()
        self._cache: dict[str, tuple[tuple[int, int], dict[str, ImageRecord]]] = {}
        self._removal_listeners: list[RemovalListener] = []
        self._free_listeners: list[FreeListener] = []

    def add_free_listener(self, listener: FreeListener) -> None:
        """Register a function to call after the files of images no project uses were deleted.

        Args:
            listener: called with the ids whose files were freed (the embedding cache drops their vectors).
        """
        self._free_listeners.append(listener)

    def add_removal_listener(self, listener: RemovalListener) -> None:
        """Register a function to call after images are removed from a project (the label store uses it).

        Args:
            listener: called with the project id and the removed ids, under the lock of the project.
        """
        self._removal_listeners.append(listener)

    @property
    def store(self) -> Path:
        """The folder of the original files.

        Returns:
            ``<workspace>/store``.
        """
        return self.projects.workspace.root / STORE_FOLDER

    @property
    def thumbs(self) -> Path:
        """The folder of the thumbnails.

        Returns:
            ``<workspace>/cache/thumbs``.
        """
        return self.projects.workspace.root / THUMBS_FOLDER

    def original_path(self, image_id: str, extension: str) -> Path:
        """Give where the original of an image is (or would be) stored.

        Args:
            image_id: the image id.
            extension: the extension of the real format.

        Returns:
            ``<workspace>/store/<id[:2]>/<id><ext>``.
        """
        return self.store / image_id[:2] / f"{image_id}{extension}"

    def mask_path(self, mask_id: str, extension: str) -> Path:
        """Give where a stored mask is (or would be).

        Args:
            mask_id: the mask id (the hash of its bytes).
            extension: the extension of the stored file.

        Returns:
            ``<workspace>/store/masks/<id[:2]>/<id><ext>``.
        """
        return self.store / MASKS_FOLDER / mask_id[:2] / f"{mask_id}{extension}"

    def thumb_path(self, image_id: str) -> Path:
        """Give where the thumbnail of an image is (or would be) cached.

        Args:
            image_id: the image id.

        Returns:
            ``<workspace>/cache/thumbs/<id[:2]>/<id>.webp``.
        """
        return self.thumbs / image_id[:2] / thumb_name(image_id)

    def load(self, project_id: str) -> Mapping[str, ImageRecord]:
        """Read the image index of a project (cached until the file changes).

        Args:
            project_id: the project id.

        Returns:
            The images by id, in import order. Do not change it.

        Raises:
            DamagedFile: if ``images.json`` cannot be read or has not the expected shape.
            UnsupportedFormatVersion: if it is newer than this version understands.
        """
        path = self.projects.path_of(project_id) / IMAGES_FILE
        try:
            stat = path.stat()
        except OSError:
            self._cache.pop(project_id, None)
            return {}
        stamp = (stat.st_mtime_ns, stat.st_size)
        cached = self._cache.get(project_id)
        if cached is not None and cached[0] == stamp:
            return cached[1]
        data = read_json(path, FORMAT_VERSION)
        try:
            records = {key: ImageRecord.from_json(key, value) for key, value in data["images"].items()}
        except (KeyError, TypeError, ValueError, AttributeError) as error:
            raise DamagedFile(path) from error
        self._cache[project_id] = (stamp, records)
        return records

    def page(self, project_id: str, offset: int, limit: int) -> tuple[int, list[ImageRecord]]:
        """Give one page of the images of a project.

        Args:
            project_id: the project id.
            offset: how many images to skip.
            limit: the most images to return.

        Returns:
            The total number of images and the images of the page, in import order.

        Raises:
            ProjectNotFound: if there is no such project.
        """
        self.projects.get(project_id)
        records = list(self.load(project_id).values())
        return len(records), records[offset : offset + limit]

    def find(self, image_id: str) -> ImageRecord | None:
        """Find an image by id in any project.

        Args:
            image_id: the image id; anything that is not 16 lower-case hex digits finds nothing.

        Returns:
            The record, or None when no project has it. A project with a damaged index is skipped.
        """
        if not ID_PATTERN.match(image_id) or not self.projects.folder.is_dir():
            return None
        for folder in sorted(self.projects.folder.iterdir()):
            if not folder.is_dir():
                continue
            try:
                record = self.load(folder.name).get(image_id)
            except AppError:
                continue
            if record is not None:
                return record
        return None

    def original_of(self, image_id: str) -> tuple[ImageRecord, Path]:
        """Give the stored original of an image that some project uses.

        Args:
            image_id: the image id.

        Returns:
            The record and the path of the original.

        Raises:
            ImageNotFound: if no project has the image.
            DamagedFile: if the original is missing from the store.
        """
        record = self.find(image_id)
        if record is None:
            raise ImageNotFound(image_id)
        path = self.original_path(record.id, record.extension)
        if not path.is_file():
            raise DamagedFile(path)
        return record, path

    def thumbnail_of(self, image_id: str) -> Path:
        """Give the thumbnail of an image, making it again when the cache lost it.

        Args:
            image_id: the image id.

        Returns:
            The path of the WebP file.

        Raises:
            ImageNotFound: if no project has the image.
            DamagedFile: if the original is missing from the store.
            ImageRefused: if the stored original can no longer be decoded.
        """
        record, original = self.original_of(image_id)
        thumb = self.thumb_path(record.id)
        if not thumb.is_file():
            read_image(original, thumb)
        return thumb

    def ingest(
        self,
        project_id: str,
        candidates: Sequence[Candidate],
        progress: Progress | None = None,
        cancelled: Cancelled | None = None,
        ignored: int = 0,
        detect_masks: bool = True,
        finished: Finished | None = None,
    ) -> ImportReport:
        """Import files into a project.

        The project is marked busy while this runs. A file that cannot be imported goes to the report with a
        reason and the import goes on; only a full disk stops it (``DiskFull``), after the images done so far
        are written to the index.

        Args:
            project_id: the project id.
            candidates: the files, see ``collect``.
            progress: called as ``progress(done, total)`` before the first file and after each one.
            cancelled: called before each file; when it returns True the import stops and the report says so.
            ignored: files left out earlier (copied into the report).
            detect_masks: keep a segmentation mask found next to its image with the image instead of
                importing it as an image (see ``masks.py`` for the rules).
            finished: called with the report once the images are in the index and the project is still marked
                busy, so nothing reads the new images as unplaced meanwhile (the registration in a task).

        Returns:
            The report.

        Raises:
            ProjectNotFound: if there is no such project.
            ProjectBusy: if another import into the project is running.
            DiskFull: if the disk has no space left.
        """
        self.projects.get(project_id)
        self._begin(project_id)
        try:
            report = self._run(project_id, candidates, progress, cancelled, ignored, detect_masks)
            if finished is not None:
                finished(report)
            return report
        finally:
            self.projects.clear_busy(project_id, IMPORT_REASON)
            with self._guard:
                self._active.discard(project_id)

    def ingest_uploads(
        self,
        project_id: str,
        uploads: Sequence[tuple[str, BinaryIO]],
        progress: Progress | None = None,
        cancelled: Cancelled | None = None,
        detect_masks: bool = True,
    ) -> ImportReport:
        """Import files sent by a browser: they are spooled to a temporary folder, imported and removed.

        Args:
            project_id: the project id.
            uploads: pairs of the name sent by the browser and the open stream of its bytes.
            progress: as in ``ingest``.
            cancelled: as in ``ingest``.
            detect_masks: as in ``ingest`` (a mask is only paired with an image sent in the same call).

        Returns:
            The report; the names are the plain file names (no folders).

        Raises:
            ProjectNotFound: if there is no such project.
            ProjectBusy: if another import into the project is running.
            DiskFull: if the disk has no space left.
        """
        spooled = self.spool_uploads(project_id, uploads)
        try:
            return self.ingest(project_id, spooled.candidates, progress, cancelled, detect_masks=detect_masks)
        finally:
            shutil.rmtree(spooled.folder, ignore_errors=True)

    def spool_uploads(
        self, project_id: str, uploads: Sequence[tuple[str, BinaryIO]], paths: Sequence[str] = ()
    ) -> Spooled:
        """Copy uploaded streams to a temporary folder, so the request can end before the import runs.

        The caller imports ``Spooled.candidates`` and then removes ``Spooled.folder``.

        Args:
            project_id: the project id.
            uploads: pairs of the name sent by the browser and the open stream of its bytes.
            paths: the relative path of each upload, in the same order (a shorter list leaves the rest
                without a folder). Only the pairing of masks uses it; the names stay plain.

        Returns:
            The folder and the files to import; the names are the plain file names (no folders).

        Raises:
            ProjectNotFound: if there is no such project.
            DiskFull: if the disk has no space left (the folder is removed).
        """
        self.projects.get(project_id)
        base = self.projects.workspace.root / UPLOAD_FOLDER
        base.mkdir(parents=True, exist_ok=True)
        folder = Path(tempfile.mkdtemp(dir=base, prefix="upload-"))
        try:
            group = now_group()
            candidates: list[Candidate] = []
            for number, (name, stream) in enumerate(uploads, 1):
                clean = clean_upload_name(name)
                suffix = Path(clean).suffix.lower()
                target = folder / f"{number:05d}{suffix if SUFFIX.match(suffix) else ''}"
                self._spool(stream, target)
                inside = upload_folder(paths[number - 1]) if number <= len(paths) else ""
                candidates.append(Candidate(target, clean, group, clean, inside))
        except BaseException:
            shutil.rmtree(folder, ignore_errors=True)
            raise
        return Spooled(folder, candidates)

    def clear_uploads(self) -> None:
        """Remove spooled uploads left by a run that stopped. Call it only when no import can be running."""
        shutil.rmtree(self.projects.workspace.root / UPLOAD_FOLDER, ignore_errors=True)

    def remove(self, project_id: str, image_ids: Iterable[str], *, free: bool = False) -> list[str]:
        """Remove images from a project.

        The index of the project changes and the listeners (the label store) are told, so the labels of the
        images go too. By default the original stays in the store because another project may use the same
        bytes, and the thumbnail stays in the cache; freeing what no project uses is then left to the garbage
        collection of the disk budget. With ``free`` the files of the images that no other project lists
        (a project in the trash counts as listing them) are deleted now, and the free listeners are told.

        Args:
            project_id: the project id.
            image_ids: the ids to remove; ids the project does not have are ignored.
            free: also delete the files of the removed images that nothing else uses.

        Returns:
            The ids that were removed, in index order.

        Raises:
            ProjectNotFound: if there is no such project.
            ProjectBusy: if a job (an import included) is using the project.
        """
        project = self.projects.get(project_id)
        wanted = set(image_ids)
        with self.projects.lock(project_id):
            reason = self.projects.busy_reason(project_id)
            if reason is not None:
                raise ProjectBusy(project.name, reason, project_id)
            records = dict(self.load(project_id))
            removed = [key for key in records if key in wanted]
            gone = [records[key] for key in removed]
            for key in removed:
                del records[key]
            if removed:
                self._write(project_id, records)
                for listener in self._removal_listeners:
                    listener(project_id, removed)
                if free:
                    self._free(gone)
            return removed

    def _used_elsewhere(self) -> tuple[set[str], set[str]] | None:
        """Collect the image ids and the mask ids that the projects list, in the workspace and in the trash.

        Returns:
            ``(image ids, mask ids)``, or None when an index cannot be read (then nothing may be freed).
        """
        root = self.projects.workspace.root
        indexes = [folder / IMAGES_FILE for folder in sorted(self.projects.folder.glob("*"))]
        indexes += sorted((root / TRASH_FOLDER).glob(f"*/{IMAGES_FILE}"))
        used: set[str] = set()
        masks: set[str] = set()
        for path in indexes:
            if not path.is_file():
                continue
            try:
                entries = read_json(path, FORMAT_VERSION)["images"]
                for key, entry in entries.items():
                    used.add(key)
                    masks.update(str(mask["id"]) for mask in entry.get("masks", []))
            except (AppError, KeyError, TypeError, AttributeError):
                return None
        return used, masks

    def _free(self, gone: Sequence[ImageRecord]) -> None:
        """Delete the files of removed images that no project lists, and tell the free listeners.

        A file that cannot be deleted (another program has it open) is left for the garbage collection.

        Args:
            gone: the records of the images just removed from a project (their index is already written).
        """
        used = self._used_elsewhere()
        if used is None:
            return
        images, masks = used
        freed: list[str] = []
        for record in gone:
            if record.id in images:
                continue
            paths = [self.original_path(record.id, record.extension), self.thumb_path(record.id)]
            paths += [self.mask_path(mask.id, mask.ext) for mask in record.masks if mask.id not in masks]
            for path in paths:
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    continue
            freed.append(record.id)
        if freed:
            for listener in self._free_listeners:
                listener(freed)

    def _begin(self, project_id: str) -> None:
        """Take the project for an import.

        Args:
            project_id: the project id.

        Raises:
            ProjectBusy: if an import into it is already running.
        """
        with self._guard:
            if project_id in self._active:
                raise ProjectBusy(self.projects.get(project_id).name, IMPORT_REASON, project_id)
            self._active.add(project_id)
        self.projects.mark_busy(project_id, IMPORT_REASON)

    def _run(
        self,
        project_id: str,
        candidates: Sequence[Candidate],
        progress: Progress | None,
        cancelled: Cancelled | None,
        ignored: int,
        detect_masks: bool,
    ) -> ImportReport:
        """Go through the files, then write the index.

        A file paired with an image by name is not imported on its own: it is checked and kept right after
        its image, and counts in the progress when it is done.

        Args:
            project_id: the project id.
            candidates: the files.
            progress: the progress callback, or None.
            cancelled: the cancel check, or None.
            ignored: files left out earlier.
            detect_masks: whether to look for segmentation masks.

        Returns:
            The report.
        """
        run = _Run(dict(self.load(project_id)), ImportReport(ignored=ignored))
        places = [(item.folder or item.group, item.name) for item in candidates]
        pairs = find_pairs(places) if detect_masks else Pairs()
        masks_of = pairs.of_image()
        run.report.masks_unsure += len(pairs.ambiguous)
        total = len(candidates) - len(pairs.masks)  # the progress counts images; masks go with their image
        done = 0
        if progress:
            progress(0, total)
        try:
            for position, candidate in enumerate(candidates):
                if position in pairs.masks:
                    continue
                if cancelled and cancelled():
                    run.report.cancelled = True
                    break
                image_id = self._ingest_one(candidate, run)
                if image_id is not None:
                    run.report.resolved[position] = image_id
                done += 1
                for mask in masks_of.get(position, []):
                    as_image = self._ingest_mask(candidates[mask], image_id, run)
                    if as_image is not None:
                        run.report.resolved[mask] = as_image
                if run.dirty >= batch_size(len(run.known)):
                    self._commit(project_id, run)
                if progress:
                    progress(done, total)
        finally:
            self._commit(project_id, run)
        return run.report

    def _ingest_one(self, candidate: Candidate, run: _Run) -> str | None:
        """Import one file, recording the result in the report of the run.

        Args:
            candidate: the file.
            run: the state of the import.

        Returns:
            The id of the image (new or the one it duplicates), or None when the file was refused.

        Raises:
            DiskFull: if the disk has no space left.
        """
        try:
            return self._import_file(candidate, run)
        except ImageRefused as error:
            run.report.refused.append(Refusal(candidate.name, error.code, error.public_params))
            return None

    def _ingest_mask(self, candidate: Candidate, image_id: str | None, run: _Run) -> str | None:
        """Keep a file paired by name as the mask of its image, or import it as an image when unsure.

        Args:
            candidate: the candidate mask.
            image_id: the id of its image; None when the image was refused.
            run: the state of the import.

        Returns:
            None when the file was kept as a mask; otherwise what ``_ingest_one`` gave for it (the id of the
            image it was imported as, or None when it was refused).

        Raises:
            DiskFull: if the disk has no space left.
        """
        record = run.known.get(image_id) if image_id else None
        if record is None:
            run.report.masks_unsure += 1
            return self._ingest_one(candidate, run)
        try:
            mask_id = hash_file(candidate.path)
        except OSError:
            mask_id = ""
        if any(mask.id == mask_id for mask in record.masks):  # an earlier import already kept it
            run.report.masks += 1
            return None
        extension = read_mask(candidate.path, record.width, record.height) if mask_id else None
        try:
            if extension is not None:
                self._store_mask(candidate.path, mask_id, extension)
        except ImageRefused:  # unreadable or changed while it was copied: let the import of an image say so
            extension = None
        if extension is None:
            run.report.masks_unsure += 1
            return self._ingest_one(candidate, run)
        reference = MaskRef(mask_id, extension, candidate.source or str(candidate.path))
        run.known[record.id] = replace(record, masks=(*record.masks, reference))
        run.report.masks += 1
        run.dirty += 1
        return None

    def _store_mask(self, path: Path, mask_id: str, extension: str) -> None:
        """Copy a mask into the store when it is not there yet.

        Args:
            path: the mask file (a BMP is converted to a PNG).
            mask_id: its id.
            extension: the extension to store it with.

        Raises:
            ImageRefused: ``unreadable_file`` if the file cannot be read or changed while it was copied.
            DiskFull: if the disk has no space left.
        """
        final = self.mask_path(mask_id, extension)
        if final.is_file():
            return
        temp, _ = self._copy(path, mask_id, final.parent)
        try:
            if path.suffix.lower() == BMP_SUFFIX:  # kept as a PNG: the store serves PNG and TIFF masks
                converted = temp.with_name(f"{temp.name}.png")
                try:
                    convert_bmp(temp, converted)
                finally:
                    temp.unlink(missing_ok=True)
                temp = converted
            replace_file(temp, final)
        except BaseException:
            temp.unlink(missing_ok=True)
            raise

    def _import_file(self, candidate: Candidate, run: _Run) -> str:
        """Hash a file and add it to the run as a new image or as a duplicate.

        Args:
            candidate: the file.
            run: the state of the import.

        Returns:
            The id of the image: the new one, or the one the file duplicates.

        Raises:
            ImageRefused: if the file cannot be imported.
            DiskFull: if the disk has no space left.
        """
        path = candidate.path
        if path.suffix.lower() not in EXTENSIONS:
            raise ImageRefused("unsupported_type")
        try:
            size = path.stat().st_size
            if size == 0:
                raise ImageRefused("empty_file")
            image_id = hash_file(path)
        except OSError as error:
            raise ImageRefused("unreadable_file") from error
        existing = run.known.get(image_id)
        if existing is not None:
            self._duplicate(existing, candidate, run)
            return image_id
        info = self._store(path, image_id)
        run.known[image_id] = ImageRecord(
            id=image_id,
            name=candidate.name,
            aliases=(),
            extension=info.extension,
            source=candidate.source or str(path),
            bytes=size,
            width=info.width,
            height=info.height,
            added=now_iso(),
            group=candidate.group,
        )
        run.report.added.append(Added(image_id, candidate.name))
        run.dirty += 1
        return image_id

    def _duplicate(self, existing: ImageRecord, candidate: Candidate, run: _Run) -> None:
        """Record a file whose bytes the project already has; a new name becomes an alias.

        Args:
            existing: the image it repeats.
            candidate: the duplicate file.
            run: the state of the import.
        """
        names = {existing.name, *existing.aliases}
        is_new = candidate.name not in names
        if is_new:
            run.known[existing.id] = replace(existing, aliases=(*existing.aliases, candidate.name))
            run.dirty += 1
        run.report.duplicates.append(Duplicate(existing.id, candidate.name, is_new))

    def _store(self, path: Path, image_id: str) -> ImageInfo:
        """Put the original in the store (when it is not there yet) and make its thumbnail.

        A new original is copied to a temporary file next to its place (checking that the copy has the hash
        of the id), decoded to make the thumbnail (which refuses a truncated or corrupted file) and only then
        moved into place, so the store never holds a file that was not validated.

        Args:
            path: the file to import.
            image_id: its id.

        Returns:
            The size and the real format of the image.

        Raises:
            ImageRefused: if the file is not a usable image or changed while it was copied.
            DiskFull: if the disk has no space left.
        """
        thumb = self.thumb_path(image_id)
        stored = self._stored_original(image_id)
        if stored is not None:  # another project already imported these bytes
            return read_image(stored, None if thumb.is_file() else thumb)
        temp, data = self._copy(path, image_id)
        try:
            # decode the bytes just copied (same bytes as the file, checked by hash): opening a file that was
            # written a moment ago is slow where an antivirus scans new files (about 25 ms against under 1 ms)
            info = read_image(io.BytesIO(data) if data is not None else temp, thumb)
            final = self.original_path(image_id, info.extension)
            replace_file(temp, final)
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
        return info

    def _stored_original(self, image_id: str) -> Path | None:
        """Find the original of an id in the store.

        Args:
            image_id: the image id.

        Returns:
            The path, or None when the store does not have it.
        """
        for extension, _ in FORMATS.values():
            candidate = self.original_path(image_id, extension)
            if candidate.is_file():
                return candidate
        return None

    def _copy(self, source: Path, image_id: str, folder: Path | None = None) -> tuple[Path, bytes | None]:
        """Copy a file into a temporary file of the store, hashing the bytes on the way.

        Args:
            source: the file.
            image_id: the id its bytes were hashed to before.
            folder: where the temporary file goes (that of the final file); by default the folder of the id.

        Returns:
            The temporary file (the caller moves or removes it) and its bytes when the file is at most
            ``IN_MEMORY_MAX`` (so the caller does not have to read it again), else None.

        Raises:
            ImageRefused: ``unreadable_file`` if the file cannot be read or its bytes are not the ones hashed.
            DiskFull: if the disk has no space left.
        """
        folder = folder or self.store / image_id[:2]
        folder.mkdir(parents=True, exist_ok=True)
        descriptor, name = tempfile.mkstemp(dir=folder, prefix=f"{image_id}.", suffix=".tmp")
        temp = Path(name)
        digest = hashlib.sha256()
        kept: list[bytes] | None = []
        size = 0
        try:
            with source.open("rb") as reader, os.fdopen(descriptor, "wb") as writer:
                while chunk := reader.read(CHUNK):
                    digest.update(chunk)
                    writer.write(chunk)
                    size += len(chunk)
                    if kept is not None and size <= IN_MEMORY_MAX:
                        kept.append(chunk)
                    else:
                        kept = None
                writer.flush()
                os.fsync(writer.fileno())
        except OSError as error:
            temp.unlink(missing_ok=True)
            if error.errno == errno.ENOSPC:
                raise DiskFull(temp) from error
            raise ImageRefused("unreadable_file") from error
        if digest.hexdigest()[:ID_LENGTH] != image_id:
            temp.unlink(missing_ok=True)
            raise ImageRefused("unreadable_file")
        return temp, None if kept is None else b"".join(kept)

    def _spool(self, stream: BinaryIO, target: Path) -> None:
        """Write an uploaded stream to a file.

        Args:
            stream: the open upload.
            target: the file to write.

        Raises:
            DiskFull: if the disk has no space left.
        """
        try:
            with target.open("wb") as writer:
                shutil.copyfileobj(stream, writer, CHUNK)
        except OSError as error:
            target.unlink(missing_ok=True)
            if error.errno == errno.ENOSPC:
                raise DiskFull(target) from error
            raise

    def _commit(self, project_id: str, run: _Run) -> None:
        """Write the index when the run changed it since the last write.

        Args:
            project_id: the project id.
            run: the state of the import.
        """
        if run.dirty:
            with self.projects.lock(project_id):
                self._write(project_id, run.known)
            run.dirty = 0

    def _write(self, project_id: str, records: Mapping[str, ImageRecord]) -> None:
        """Write ``images.json`` and refresh the cache.

        Args:
            project_id: the project id.
            records: all the images of the project, in order.
        """
        path = self.projects.path_of(project_id) / IMAGES_FILE
        data: JsonObject = {
            "format_version": FORMAT_VERSION,
            "images": {key: record.to_json() for key, record in records.items()},
        }
        write_json(path, data)
        stat = path.stat()
        self._cache[project_id] = ((stat.st_mtime_ns, stat.st_size), dict(records))
