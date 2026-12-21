"""Where the labels are kept: the label file of an image, its index and the checks every write makes."""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Protocol

from continuous_learning.core.errors import AppError
from continuous_learning.core.errors_data import ImageNotFound
from continuous_learning.core.errors_labels import LabelConflict
from continuous_learning.core.errors_projects import DamagedFile, WriteFailed
from continuous_learning.core.stamp_cache import StampCache, file_stamp
from continuous_learning.core.storage import JsonObject, Stamp, backup_of, read_json, utc_now, write_json
from continuous_learning.labeling.classes.constants import FORMAT_VERSION, HUMAN, IMPORT, LABELS_FOLDER
from continuous_learning.labeling.classes.filters import file_masks
from continuous_learning.labeling.classes.label_index import (
    LABEL_SUFFIX,
    SAVE_EVERY,
    LabelEntry,
    LabelIndex,
    save_cache,
    scan,
)
from continuous_learning.labeling.classes.records import (
    MIGRATIONS,
    LabelFile,
    LabelRecord,
    ReferenceLabel,
    stamp_of,
)
from continuous_learning.labeling.classes.review import (
    is_pending,
)
from continuous_learning.labeling.classes.summaries import is_image_id
from continuous_learning.labeling.shapes.mask_files import prune, remove_image
from continuous_learning.projects.data_changes import index_name
from continuous_learning.projects.image_records import ImageRecord
from continuous_learning.projects.project_models import CLASSIFICATION, require_type
from continuous_learning.projects.projects import Projects


class StoredImages(Protocol):
    """What the label store and the label views need of the image store: the images of a project."""

    def load(self, project_id: str) -> Mapping[str, ImageRecord]:
        """Give the images of a project by id."""
        ...

    def active(self, project_id: str) -> Mapping[str, ImageRecord]:
        """Give the images of a project that are neither excluded nor in the trash, by id."""
        ...

    def excluded(self, project_id: str) -> Mapping[str, ImageRecord]:
        """Give the images of a project that are excluded, by id."""
        ...


class LabelStore:
    """Where the labels are kept: the label file of an image, its index and the checks every write makes."""

    def __init__(self, projects: Projects, images: StoredImages) -> None:
        self.projects = projects
        self.images = images
        self._indexes: dict[tuple[str, str], LabelIndex] = {}
        self._stamped: StampCache[tuple[str, str, str], LabelRecord] = StampCache()

    def path_of(self, project_id: str, image_id: str) -> Path:
        """Give where the label file of an image is (or would be).

        Args:
            project_id: the project id.
            image_id: the image id.

        Returns:
            ``<project>/labels/<image_id>.json``.
        """
        return self.projects.path_of(project_id) / LABELS_FOLDER / f"{image_id}{LABEL_SUFFIX}"

    def get(self, project_id: str, image_id: str, *, annotation_type: str = CLASSIFICATION) -> LabelRecord:
        """Read the label of an image in an annotation type.

        Args:
            project_id: the project id.
            image_id: the image id.
            annotation_type: the annotation type.

        Returns:
            The label; an image that was never labelled in the annotation type gives revision 0 and no class.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            ImageNotFound: if the project does not list the image.
            DamagedFile: if its label file cannot be read.
            UnsupportedFormatVersion: if the file is newer than this version understands.
        """
        require_type(self.projects.get(project_id), annotation_type)
        self._ensure_image(project_id, image_id)
        return self._read(project_id, image_id).record(annotation_type)

    def _pending_suggestions(
        self, project_id: str, annotation_type: str, only: Sequence[str] | None, kinds: frozenset[str]
    ) -> list[tuple[str, tuple[JsonObject, ...]]]:
        """Read the suggestions of some kinds of the images pending review.

        Args:
            project_id: the project id.
            annotation_type: the annotation type.
            only: when given, only these image ids; ids the project does not have are skipped.
            kinds: the kinds of suggestion to keep.

        Returns:
            ``[(image_id, suggestions)]`` in import order; an image with none of the kinds is left out.
        """
        require_type(self.projects.get(project_id), annotation_type)
        known = self.images.active(project_id)
        wanted: Iterable[str] = known if only is None else [item for item in only if item in known]
        with self.projects.lock(project_id):
            entries = self._index(project_id, annotation_type).entries
            waiting = [image_id for image_id in wanted if is_pending(entries.get(image_id))]
        found: list[tuple[str, tuple[JsonObject, ...]]] = []
        for image_id in waiting:
            record = self._read(project_id, image_id).record(annotation_type)
            kept = tuple(item for item in record.suggestions if item.get("kind") in kinds)
            if kept:
                found.append((image_id, kept))
        return found

    def clear_type(self, project_id: str, annotation_type: str) -> int:
        """Empty the label of an annotation type in every label file of a project (the type is being removed).

        The emptied blocks stay in the files (so a file with another type stays format 2, which older
        versions refuse even after the type is gone). Each block that holds anything is emptied (classes,
        objects and suggestions) with the next revision,
        so a revision is never reused if the annotation type is added again; damaged files are left as they
        are. The index of the annotation type and its saved cache are dropped.

        Args:
            project_id: the project id.
            annotation_type: the annotation type.

        Returns:
            The number of label files changed.

        Raises:
            WriteFailed: if a label file stays locked by another program.
            DiskFull: if the disk has no space left.
        """
        changed = 0
        folder = self.projects.path_of(project_id) / LABELS_FOLDER
        with self.projects.lock(project_id):
            for path in sorted(folder.glob(f"*{LABEL_SUFFIX}")) if folder.is_dir() else ():
                image_id = path.name.removesuffix(LABEL_SUFFIX)
                if not is_image_id(image_id):
                    continue
                try:
                    stored = self._read_path(path, image_id)
                except AppError:
                    continue
                current = stored.record(annotation_type)
                if not current.has_content:
                    continue
                emptied = LabelRecord(
                    image_id,
                    current.rev + 1,
                    updated=stamp_of(HUMAN, utc_now(), None),
                    annotation_type=annotation_type,
                )
                self._store(project_id, stored.with_record(emptied), annotation_type)
                changed += 1
            self._indexes.pop((project_id, annotation_type), None)
            self._cache_path(project_id, annotation_type).unlink(missing_ok=True)
        return changed

    def discard(self, project_id: str, image_ids: Iterable[str]) -> None:
        """Delete the labels of images that left the project (the whole file, every type, and its masks).

        Args:
            project_id: the project id.
            image_ids: the ids; ids without a label are ignored.

        Raises:
            WriteFailed: if another program keeps a label file open.
        """
        with self.projects.lock(project_id):
            indexes = self._loaded(project_id)
            for image_id in image_ids:
                if not is_image_id(image_id):
                    continue
                path = self.path_of(project_id, image_id)
                try:
                    path.unlink(missing_ok=True)
                    backup_of(path).unlink(missing_ok=True)
                except PermissionError as error:
                    raise WriteFailed(path) from error
                remove_image(self.projects.path_of(project_id), image_id)
                self._forget_images(project_id, {image_id})
                for index in indexes:
                    if image_id in index.stamps:
                        index.drop(image_id)

    def flush(self) -> None:
        """Save the index files that have changes not yet saved (the server calls it when it stops)."""
        for (project_id, annotation_type), index in list(self._indexes.items()):
            if index.unsaved and self.projects.path_of(project_id).is_dir():
                with self.projects.lock(project_id):
                    save_cache(index, self._cache_path(project_id, annotation_type))

    @staticmethod
    def _after_label(reference: ReferenceLabel | None, via: str | None, stamp: str) -> ReferenceLabel | None:
        """Decide what happens to the reference of an image when its class is set.

        A class that came with the same import moves the reference into the label (it is dropped); a class a
        person gave marks the image as seen, so it leaves the evaluation.

        Args:
            reference: the reference before the write, or None.
            via: how the class was set (``import``, ``batch`` or None).
            stamp: the time of the write.

        Returns:
            The reference to keep: None, the same one, or the same one with ``seen_at``.
        """
        if reference is None or via == IMPORT:
            return None
        return reference if reference.seen_at is not None else replace(reference, seen_at=stamp)

    def _checked(
        self, project_id: str, image_id: str, annotation_type: str, rev: int | None
    ) -> tuple[LabelFile, LabelRecord]:
        """Read the current label and compare the revision of the annotation type with the one the client saw.

        Args:
            project_id: the project id.
            image_id: the image id.
            annotation_type: the annotation type.
            rev: the revision to expect, or None to not check.

        Returns:
            The label file and the current label of the annotation type.

        Raises:
            LabelConflict: if ``rev`` is given and is not the current revision of the annotation type.
        """
        stored = self._read(project_id, image_id)
        current = stored.record(annotation_type)
        if rev is not None and rev != current.rev:
            raise LabelConflict(image_id, rev, current.to_json())
        return stored, current

    def _ensure_image(self, project_id: str, image_id: str) -> None:
        """Check that the project lists the image (so a label file is only opened for a real id).

        Args:
            project_id: the project id.
            image_id: the image id.

        Raises:
            ImageNotFound: if the project does not list it.
        """
        if image_id not in self.images.load(project_id):
            raise ImageNotFound(image_id)

    def _read(self, project_id: str, image_id: str) -> LabelFile:
        """Read a label file; no file is a file without any block (every annotation type at revision 0).

        Args:
            project_id: the project id.
            image_id: the image id.

        Returns:
            The label file.

        Raises:
            DamagedFile: if the file cannot be read or has not the expected shape.
            UnsupportedFormatVersion: if it is newer than this version understands.
        """
        path = self.path_of(project_id, image_id)
        if not path.is_file():
            return LabelFile(image_id)
        return self._read_path(path, image_id)

    @staticmethod
    def _read_path(path: Path, image_id: str) -> LabelFile:
        """Read one label file.

        Args:
            path: the file.
            image_id: the image id.

        Returns:
            The label file.

        Raises:
            DamagedFile: if the file cannot be read or has not the expected shape.
            UnsupportedFormatVersion: if it is newer than this version understands.
        """
        try:
            return LabelFile.from_json(image_id, read_json(path, FORMAT_VERSION, MIGRATIONS, backup=True))
        except (KeyError, TypeError, ValueError, AttributeError) as error:
            raise DamagedFile(path) from error

    def _peek(self, project_id: str, image_id: str, annotation_type: str) -> LabelRecord | None:
        """Read the label of an image without the lock of the project and without restoring its backup.

        A write meanwhile replaces the file atomically, so the read gives the old or the new label; a file
        that cannot be read is left to the next locked read, which restores it.

        Args:
            project_id: the project id.
            image_id: the image id.
            annotation_type: the annotation type.

        Returns:
            The label, or None when the file is missing or cannot be read.
        """
        path = self.path_of(project_id, image_id)
        try:
            return LabelFile.from_json(image_id, read_json(path, FORMAT_VERSION, MIGRATIONS)).record(
                annotation_type
            )
        except (AppError, OSError, KeyError, TypeError, ValueError, AttributeError):
            return None

    @staticmethod
    def _entry_of(annotation_type: str, path: Path) -> LabelEntry:
        """Read the index entry of a label file in an annotation type (the id is the file name).

        Args:
            annotation_type: the annotation type.
            path: the file.

        Returns:
            The entry.

        Raises:
            AppError: if the file is damaged or newer than this version understands.
        """
        return (
            LabelStore._read_path(path, path.name.removesuffix(LABEL_SUFFIX)).record(annotation_type).entry()
        )

    def _store(self, project_id: str, stored: LabelFile, annotation_type: str) -> None:
        """Write a label file, remove the mask files no longer used and update the loaded indexes.

        The file being replaced is kept as ``<name>.bak``, so the masks it points at stay too: a restore from
        the copy finds its masks. Only the files neither the new label nor that copy point at are removed.

        The index of the annotation type that changed is built first when it is not loaded yet, so it is saved
        on ``flush`` and a restart does not read the files again.

        Args:
            project_id: the project id.
            stored: the label file.
            annotation_type: the annotation type whose label changed.

        Raises:
            WriteFailed: if the file stays locked by another program.
            DiskFull: if the disk has no space left.
        """
        self._index(project_id, annotation_type)
        path = self.path_of(project_id, stored.image_id)
        kept = self._previous_masks(path, stored.image_id)
        write_json(path, stored.to_json(), backup=True)
        stamp = file_stamp(path.stat())
        self._forget_images(project_id, {stored.image_id})
        self._stamped.put_written(
            (project_id, annotation_type, stored.image_id), stamp, stored.record(annotation_type)
        )
        prune(self.projects.path_of(project_id), stored.image_id, file_masks(stored) | kept)
        for (owner, other_type), index in list(self._indexes.items()):
            if owner != project_id:
                continue
            index.put(stored.record(other_type).entry(), stamp)
            if index.unsaved >= SAVE_EVERY:
                save_cache(index, self._cache_path(project_id, other_type))

    @staticmethod
    def _previous_masks(path: Path, image_id: str) -> set[str]:
        """Collect the mask files the label file about to be replaced points at (it becomes the backup).

        Args:
            path: the label file.
            image_id: the image id.

        Returns:
            The ``png`` paths; none when there is no file or it cannot be read.
        """
        if not path.is_file():
            return set()
        try:
            return file_masks(LabelStore._read_path(path, image_id))
        except AppError:
            return set()

    def _cache_path(self, project_id: str, annotation_type: str) -> Path:
        """Give the file where the index of an annotation type is saved.

        Args:
            project_id: the project id.
            annotation_type: the annotation type.

        Returns:
            ``<project>/labels.index.json`` for classification, ``<project>/labels.<type>.index.json`` else.
        """
        return self.projects.path_of(project_id) / index_name(annotation_type)

    def _loaded(self, project_id: str) -> list[LabelIndex]:
        """Give the indexes of a project that are in memory.

        Args:
            project_id: the project id.

        Returns:
            The indexes, one per annotation type already used.
        """
        return [index for (owner, _), index in self._indexes.items() if owner == project_id]

    def _index(self, project_id: str, annotation_type: str = CLASSIFICATION) -> LabelIndex:
        """Give the index of an annotation type of a project, building it on first use.

        Args:
            project_id: the project id.
            annotation_type: the annotation type.

        Returns:
            The index (callers that read all of it hold the lock of the project).
        """
        with self.projects.lock(project_id):
            index = self._indexes.get((project_id, annotation_type))
            if index is None:
                folder = self.projects.path_of(project_id) / LABELS_FOLDER
                cache = self._cache_path(project_id, annotation_type)
                index, read = scan(folder, cache, partial(self._entry_of, annotation_type), is_image_id)
                if read:
                    save_cache(index, cache)
                self._indexes[(project_id, annotation_type)] = index
            return index

    def stamped_records(
        self, project_id: str, annotation_type: str, known: Iterable[str], started: bool = False
    ) -> list[tuple[str, LabelRecord]]:
        """Give the labels of the images marked complete, reading only the files not seen in their state.

        The index tells which images are wanted and the stamp of their files, under the lock. The files are
        read after the lock is released. Each label is kept with the stamp it was read or written with, so a
        file is read again only after another program changed it; a write of this process keeps its label
        itself. A write meanwhile gives the old or the new label (the file is replaced atomically), and the
        label read then is not kept.

        Args:
            project_id: the project id.
            annotation_type: the annotation type.
            known: the image ids of the project, in import order.
            started: True to give the images in progress too (any work in the annotation type).

        Returns:
            ``[(image_id, label)]`` in the order of ``known``.

        Raises:
            DamagedFile: if a label file cannot be read.
        """
        with self.projects.lock(project_id):
            index = self._index(project_id, annotation_type)
            wanted = [
                (image_id, index.stamps[image_id])
                for image_id in known
                if (entry := index.entries.get(image_id)) is not None
                and (entry.started if started else entry.complete)
            ]
        return [
            (image_id, self._stamped_record(project_id, annotation_type, image_id, stamp))
            for image_id, stamp in wanted
        ]

    def _stamped_record(
        self, project_id: str, annotation_type: str, image_id: str, stamp: Stamp
    ) -> LabelRecord:
        """Give the label of an image as its file was at a stamp, read only when not kept for that stamp.

        The file is read without the lock; a file that cannot be read that way is read again under the lock,
        which restores its backup.

        Args:
            project_id: the project id.
            annotation_type: the annotation type.
            image_id: the image id.
            stamp: the stamp of the file in the index.

        Returns:
            The label.

        Raises:
            DamagedFile: if the label file cannot be read.
        """
        key = (project_id, annotation_type, image_id)
        kept = self._stamped.get(key, stamp)
        if kept is not None:
            return kept
        token = self._stamped.token()
        record = self._peek(project_id, image_id, annotation_type)
        if record is None:
            with self.projects.lock(project_id):
                record = self._read(project_id, image_id).record(annotation_type)
        self._stamped.put_read(key, stamp, token, record)
        return record

    def _forget_images(self, project_id: str, image_ids: set[str]) -> None:
        """Drop the labels kept in memory of images whose label file this process wrote or removed.

        Every annotation type of the file goes: one write replaces all its blocks.

        Args:
            project_id: the project id.
            image_ids: the image ids.
        """
        self._stamped.drop_where(lambda key: key[0] == project_id and key[2] in image_ids)
