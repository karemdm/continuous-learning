"""The store of the images: the index of a project, the paths of the files, listing and removal."""

import os
import threading
from collections.abc import Collection, Iterable, Mapping, Sequence
from pathlib import Path

from continuous_learning.core.errors import AppError
from continuous_learning.core.errors_data import ImageFileMissing, ImageNotFound
from continuous_learning.core.errors_projects import DamagedFile, ProjectBusy
from continuous_learning.core.stamp_cache import StampCache, file_stamp
from continuous_learning.core.storage import JsonObject, read_json, write_json
from continuous_learning.data.media.exclusions import Exclusions
from continuous_learning.data.media.geometry_ignores import GeometryIgnores
from continuous_learning.data.media.image_marks import ImageMarks
from continuous_learning.data.media.image_notes import ImageNotes
from continuous_learning.data.media.image_trash_file import TRASH_FILE, read_trash
from continuous_learning.data.media.store_sweep import unlisted
from continuous_learning.data.media.tags import Tags
from continuous_learning.data.media.thumbnails import (
    SCREEN_QUALITY,
    SCREEN_SIZE,
    read_image,
    screen_name,
    thumb_name,
)
from continuous_learning.projects.image_records import (
    FORMAT_VERSION,
    ID_PATTERN,
    IMAGES_FILE,
    MASKS_FOLDER,
    STAGING_PREFIX,
    STORE_FOLDER,
    THUMBS_FOLDER,
    UPLOAD_FOLDER,
    FreeListener,
    ImageRecord,
    ImportRun,
    RemovalListener,
)
from continuous_learning.projects.project_models import TRASH_FOLDER
from continuous_learning.projects.projects import Projects


class ImageStore:
    """The store of the images: the index of a project, the paths of the files, listing and removal.

    It also holds the side files kept per image (the hidden images, tags, marks, notes and geometry ignores),
    and is where each one is told when images are deleted for good.
    """

    def __init__(self, projects: Projects) -> None:
        self.projects = projects
        self._guard = threading.Lock()
        self._active: set[str] = set()
        self._cache: StampCache[str, dict[str, ImageRecord]] = StampCache()
        self._unexcluded: dict[str, tuple[object, frozenset[str], Mapping[str, ImageRecord]]] = {}
        self.exclusions = Exclusions(projects)
        self.tags = Tags(projects)
        self.marks = ImageMarks(projects)
        self.notes = ImageNotes(projects)
        self.geometry_ignores = GeometryIgnores(projects)
        side_files = (self.exclusions, self.tags, self.marks, self.notes, self.geometry_ignores)
        self._removal_listeners: list[RemovalListener] = [store.discard for store in side_files]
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

    def original_files(self, extensions: Mapping[str, str]) -> dict[str, str]:
        """Give where the originals of many images are, as plain strings (``original_path`` for each).

        Building one ``Path`` per image costs seconds on a project of a hundred thousand images; the strings
        name the same files.

        Args:
            extensions: the extension of each image, by image id.

        Returns:
            The path of each original, by image id.
        """
        root, sep = os.fspath(self.store), os.sep
        return {
            image_id: f"{root}{sep}{image_id[:2]}{sep}{image_id}{extension}"
            for image_id, extension in extensions.items()
        }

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

    def screen_path(self, image_id: str) -> Path:
        """Give where the screen-sized view of an image is (or would be) cached.

        Args:
            image_id: the image id.

        Returns:
            ``<workspace>/cache/thumbs/<id[:2]>/<id>.screen.jpg``.
        """
        return self.thumbs / image_id[:2] / screen_name(image_id)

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
            self._cache.drop(project_id)
            return {}
        stamp = file_stamp(stat)
        cached = self._cache.get(project_id, stamp)
        if cached is not None:
            return cached
        token = self._cache.token()
        data = read_json(path, FORMAT_VERSION, backup=True)
        try:
            records = {key: ImageRecord.from_json(key, value) for key, value in data["images"].items()}
        except (KeyError, TypeError, ValueError, AttributeError) as error:
            raise DamagedFile(path) from error
        self._cache.put_read(project_id, stamp, token, records)
        return records

    def active(self, project_id: str) -> Mapping[str, ImageRecord]:
        """Read the images of a project that learning, measuring, counts, queues and exports may use.

        The excluded images (``data/media/exclusions.py``) are left out; ``load`` still gives every image.
        While neither the index nor the exclusions change, every call gives the same mapping, so a count kept
        for it (``LabelIndex.summaries``) is still good.

        Args:
            project_id: the project id.

        Returns:
            The images by id, in import order. Do not change it.

        Raises:
            DamagedFile: if ``images.json`` cannot be read or has not the expected shape.
        """
        records = self.load(project_id)
        hidden = self.exclusions.excluded_ids(project_id)
        if not hidden:
            return records
        kept = self._unexcluded.get(project_id)
        if kept is not None and kept[0] is records and kept[1] == hidden:
            return kept[2]
        shown = {key: item for key, item in records.items() if key not in hidden}
        self._unexcluded[project_id] = (records, hidden, shown)
        return shown

    def excluded(self, project_id: str) -> Mapping[str, ImageRecord]:
        """Read the excluded images of a project (the ones the project still lists).

        Args:
            project_id: the project id.

        Returns:
            The images by id, in import order.

        Raises:
            DamagedFile: if ``images.json`` cannot be read or has not the expected shape.
        """
        hidden = self.exclusions.excluded_ids(project_id)
        return {key: item for key, item in self.load(project_id).items() if key in hidden}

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
        return self._find_trashed(image_id)

    def _find_trashed(self, image_id: str) -> ImageRecord | None:
        """Find an image that a project holds in its trash (its files stay served for the Trash view).

        Args:
            image_id: the image id (already checked).

        Returns:
            The record, or None.
        """
        for folder in sorted(self.projects.folder.iterdir()):
            try:
                entry = read_trash(folder).get(image_id) if folder.is_dir() else None
            except AppError:
                continue
            if entry is not None:
                return entry.record
        return None

    def original_of(self, image_id: str) -> tuple[ImageRecord, Path]:
        """Give the stored original of an image that some project uses.

        Args:
            image_id: the image id.

        Returns:
            The record and the path of the original.

        Raises:
            ImageNotFound: if no project has the image.
            ImageFileMissing: if the original is missing from the store.
        """
        record = self.find(image_id)
        if record is None:
            raise ImageNotFound(image_id)
        path = self.original_path(record.id, record.extension)
        if not path.is_file():
            raise ImageFileMissing(record.id)
        return record, path

    def thumbnail_of(self, image_id: str) -> Path:
        """Give the thumbnail of an image, making it again when the cache lost it.

        Args:
            image_id: the image id.

        Returns:
            The path of the WebP file.

        Raises:
            ImageNotFound: if no project has the image.
            ImageFileMissing: if the original is missing from the store.
            ImageRefused: if the stored original can no longer be decoded.
        """
        record, original = self.original_of(image_id)
        thumb = self.thumb_path(record.id)
        if not thumb.is_file():
            read_image(original, thumb)
        return thumb

    def screen_of(self, image_id: str) -> Path:
        """Give the screen-sized view of an image, making it when it is not cached yet.

        Args:
            image_id: the image id.

        Returns:
            The path of the JPEG file (``SCREEN_SIZE`` px on the long side, upright, 8 bits).

        Raises:
            ImageNotFound: if no project has the image.
            ImageFileMissing: if the original is missing from the store.
            ImageRefused: if the stored original can no longer be decoded.
        """
        record, original = self.original_of(image_id)
        screen = self.screen_path(record.id)
        if not screen.is_file():
            read_image(original, screen, SCREEN_SIZE, SCREEN_QUALITY)
        return screen

    def remove(
        self,
        project_id: str,
        image_ids: Iterable[str],
        *,
        free: bool = False,
        notify: bool = True,
        reading_ok: bool = False,
    ) -> list[str]:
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
            notify: tell the removal listeners (the labels and the tasks forget the images); the trash passes
                False to keep the labels, and takes the images out of their tasks itself.
            reading_ok: do not wait for a job that only reads the images (for when the files stay).

        Returns:
            The ids that were removed, in index order.

        Raises:
            ProjectNotFound: if there is no such project.
            ProjectBusy: if a job (an import included) is using the project.
        """
        project = self.projects.get(project_id)
        wanted = set(image_ids)
        with self.projects.lock(project_id):
            reason = self.projects.busy_reason(project_id, reading_ok)
            if reason is not None:
                raise ProjectBusy(project.name, reason, project_id)
            records = dict(self.load(project_id))
            removed = [key for key in records if key in wanted]
            gone = [records[key] for key in removed]
            for key in removed:
                del records[key]
            if removed:
                self._write(project_id, records)
                if notify:
                    self.notify_removed(project_id, removed)
                if free:
                    self._free(gone)
            return removed

    def notify_removed(self, project_id: str, image_ids: Sequence[str]) -> None:
        """Tell the removal listeners that images are gone for good (their labels are discarded).

        Args:
            project_id: the project id.
            image_ids: the ids.
        """
        for listener in self._removal_listeners:
            listener(project_id, list(image_ids))

    def restore(self, project_id: str, records: Sequence[ImageRecord]) -> list[str]:
        """Put images back in the index of a project (the ones it lists already are skipped).

        Args:
            project_id: the project id.
            records: the images, as the project listed them.

        Returns:
            The ids that were added.

        Raises:
            ProjectNotFound: if there is no such project.
            ProjectBusy: if a job (an import included) is using the project.
        """
        project = self.projects.get(project_id)
        with self.projects.lock(project_id):
            reason = self.projects.busy_reason(project_id)
            if reason is not None:
                raise ProjectBusy(project.name, reason, project_id)
            current = dict(self.load(project_id))
            added = [item.id for item in records if item.id not in current]
            for item in records:
                current.setdefault(item.id, item)
            if added:
                self._write(project_id, current)
            return added

    def _used_elsewhere(self, skip: Path | None = None) -> tuple[set[str], set[str]] | None:
        """Collect the image ids and the mask ids that the projects list, in the workspace and in the trash.

        The staging folder of a project archive being imported counts too: its images are in no project yet.

        Args:
            skip: a project folder whose indexes are left out, or None.

        Returns:
            ``(image ids, mask ids)``, or None when an index cannot be read (then nothing may be freed).
        """
        root = self.projects.workspace.root
        folders = [folder for folder in sorted(self.projects.folder.glob("*")) if folder != skip]
        indexes = [folder / IMAGES_FILE for folder in folders]
        indexes += [folder / TRASH_FILE for folder in folders]
        indexes += sorted((root / TRASH_FOLDER).glob(f"*/{IMAGES_FILE}"))
        indexes += sorted((root / TRASH_FOLDER).glob(f"*/{TRASH_FILE}"))
        indexes += sorted((root / UPLOAD_FOLDER).glob(f"{STAGING_PREFIX}*/{IMAGES_FILE}"))
        indexes += sorted((root / UPLOAD_FOLDER).glob(f"{STAGING_PREFIX}*/{TRASH_FILE}"))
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

    def kept_by_others(self, project_id: str, image_ids: Collection[str]) -> int:
        """Count the images whose files stay when a project is deleted: another project or a trash lists them.

        Args:
            project_id: the project id.
            image_ids: the images of the project.

        Returns:
            How many of them are listed elsewhere; all of them when an index cannot be read (nothing is freed
            then).
        """
        used = self._used_elsewhere(self.projects.path_of(project_id))
        if used is None:
            return len(image_ids)
        return sum(1 for item in image_ids if item in used[0])

    def free_unlisted(self, gone: Sequence[ImageRecord]) -> None:
        """Delete the files of the images of a project that was deleted, when no project lists them.

        Call it after the project folder left the workspace (a project still in the trash counts as listing
        its images).

        Args:
            gone: the records the deleted project listed.
        """
        self._free(gone)

    def free_orphans(self) -> list[str]:
        """Delete every original, mask and thumbnail no project lists, in the workspace or in the trash.

        Run it only while no import runs: an import copies a file before its index lists it. A file that
        cannot be deleted (another program has it open) stays.

        Returns:
            The ids of the images whose original or thumbnail went, sorted; none when an index cannot be read
            (nothing goes then).
        """
        used = self._used_elsewhere()
        if used is None:
            return []
        images, masks = used
        freed: set[str] = set()
        found = [*unlisted(self.store, images), *unlisted(self.thumbs, images)]
        for image_id, path in found:
            if _unlink(path):
                freed.add(image_id)
        for _, path in unlisted(self.store / MASKS_FOLDER, masks):
            _unlink(path)
        if freed:
            for listener in self._free_listeners:
                listener(sorted(freed))
        return sorted(freed)

    def _free(self, gone: Sequence[ImageRecord]) -> None:
        """Delete the files of removed images that no project lists, and tell the free listeners.

        A file that cannot be deleted (another program has it open) is left for the garbage collection.
        Nothing is deleted while an import runs in the workspace: it may reuse the original of an id before
        its index lists it. The files left then go with the next clean of the store (``free_orphans``).

        Args:
            gone: the records of the images just removed from a project (their index is already written).
        """
        freed: list[str] = []
        with self._guard:  # an import cannot start while the files go
            used = None if self._active else self._used_elsewhere()
            if used is None:
                return
            images, masks = used
            for record in gone:
                if record.id in images:
                    continue
                paths = [
                    self.original_path(record.id, record.extension),
                    self.thumb_path(record.id),
                    self.screen_path(record.id),
                ]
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

    def _commit(self, project_id: str, run: ImportRun) -> None:
        """Write the index when the run changed it since the last write, then tell ``run.saved``.

        Args:
            project_id: the project id.
            run: the state of the import.
        """
        if run.dirty:
            with self.projects.lock(project_id):
                self._write(project_id, run.known)
            run.dirty = 0
            if run.saved is not None:
                run.saved(run.report)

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
        write_json(path, data, backup=True, compact=True)
        self._cache.put_written(project_id, file_stamp(path.stat()), dict(records))


def _unlink(path: Path) -> bool:
    """Delete a file of the store.

    Args:
        path: the file.

    Returns:
        True when it is gone; False when another program keeps it open.
    """
    try:
        path.unlink(missing_ok=True)
    except OSError:
        return False
    return True
