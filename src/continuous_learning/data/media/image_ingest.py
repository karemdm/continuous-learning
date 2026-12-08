"""Importing images from a folder or an upload into the store, in batches that a job can cancel."""

import errno
import hashlib
import io
import os
import shutil
import tempfile
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import BinaryIO

from continuous_learning.core.errors_data import ImageRefused
from continuous_learning.core.errors_projects import DiskFull, ProjectBusy
from continuous_learning.core.storage import replace_file
from continuous_learning.core.workspace import now_iso
from continuous_learning.data.media.image_collect import (
    batch_size,
    clean_upload_name,
    hash_file,
    now_group,
    upload_folder,
)
from continuous_learning.data.media.image_records import (
    CHUNK,
    EXTENSIONS,
    ID_LENGTH,
    IMPORT_REASON,
    IN_MEMORY_MAX,
    SUFFIX,
    UPLOAD_FOLDER,
    Added,
    Cancelled,
    Candidate,
    Duplicate,
    Finished,
    ImageRecord,
    ImportReport,
    MaskRef,
    Progress,
    Refusal,
    Spooled,
    _Run,
)
from continuous_learning.data.media.image_store import ImageStore
from continuous_learning.data.media.masks import BMP_SUFFIX, Pairs, convert_bmp, find_pairs, read_mask
from continuous_learning.data.media.thumbnails import FORMATS, ImageInfo, read_image


class ImageIngest(ImageStore):
    """Importing images from a folder or an upload into the store, in batches that a job can cancel."""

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
