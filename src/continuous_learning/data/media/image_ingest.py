"""Importing images from a folder or an upload into the store, in batches that a job can cancel."""

import errno
import hashlib
import io
import os
import shutil
import tempfile
from collections import deque
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import BinaryIO

from continuous_learning.core.errors_data import ImageRefused
from continuous_learning.core.errors_projects import DiskFull, ProjectBusy
from continuous_learning.core.job_entry import Cancelled, Progress
from continuous_learning.core.storage import replace_file, utc_now
from continuous_learning.data.media.image_collect import (
    batch_size,
    clean_upload_name,
    common_folder,
    hash_file,
    inner_path,
    now_group,
    upload_folder,
)
from continuous_learning.data.media.image_parallel import AHEAD_PER_WORKER, Prepared, Probe, worker_count
from continuous_learning.data.media.image_store import ImageStore
from continuous_learning.data.media.masks import BMP_SUFFIX, Pairs, convert_bmp, find_pairs, read_mask
from continuous_learning.data.media.thumbnails import FORMATS, ImageInfo, read_image
from continuous_learning.projects.image_records import (
    CHUNK,
    EXTENSIONS,
    ID_LENGTH,
    IMPORT_REASON,
    IN_MEMORY_MAX,
    SUFFIX,
    UPLOAD_FOLDER,
    Added,
    Candidate,
    Duplicate,
    Finished,
    ImageRecord,
    ImportReport,
    ImportRun,
    MaskRef,
    Refusal,
    Spooled,
)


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
        saved: Finished | None = None,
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
            saved: called with the report so far after each write of the index (see ``ImportRun.saved``).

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
            report = self._run(project_id, candidates, progress, cancelled, ignored, detect_masks, saved)
            if finished is not None:
                finished(report)
            return report
        finally:
            self.projects.clear_busy(project_id, IMPORT_REASON)
            with self._guard:
                self._active.discard(project_id)

    def spool_uploads(
        self, project_id: str, uploads: Sequence[tuple[str, BinaryIO]], paths: Sequence[str] = ()
    ) -> Spooled:
        """Copy uploaded streams to a temporary folder, so the request can end before the import runs.

        The import job of the files moves ``Spooled.folder`` into its run folder (``data/importing/jobs.py``).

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
                candidates.append(
                    Candidate(target, clean, group, f"{inside}/{clean}" if inside else clean, inside)
                )
        except BaseException:
            shutil.rmtree(folder, ignore_errors=True)
            raise
        return Spooled(folder, candidates)

    def clear_uploads(self) -> None:
        """Remove what a stopped run left in ``tmp`` (uploads, staged archives). Only when no import runs."""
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
        saved: Finished | None = None,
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
            saved: called after each write of the index, or None.

        Returns:
            The report.
        """
        run = ImportRun(
            dict(self.load(project_id)),
            ImportReport(ignored=ignored),
            root=common_folder(candidates),
            saved=saved,
        )
        places = [(item.folder or item.group, item.name) for item in candidates]
        pairs = find_pairs(places) if detect_masks else Pairs()
        masks_of = pairs.of_image()
        run.report.masks_unsure += len(pairs.ambiguous)
        images = [position for position in range(len(candidates)) if position not in pairs.masks]
        total = len(images)  # the progress counts images; masks go with their image
        workers = worker_count()
        upcoming = iter(images)
        pending: deque[tuple[int, Future[Prepared]]] = deque()
        if progress:
            progress(0, total)
        try:
            with ThreadPoolExecutor(workers, thread_name_prefix="import") as pool:
                try:
                    for done in range(1, total + 1):
                        self._submit_ahead(
                            pool, pending, upcoming, candidates, run, workers * AHEAD_PER_WORKER
                        )
                        if cancelled and cancelled():
                            run.report.cancelled = True
                            break
                        position, future = pending.popleft()
                        self._take(project_id, candidates, position, future.result(), masks_of, run)
                        if progress:
                            progress(done, total)
                finally:
                    for _, future in pending:
                        future.cancel()  # files not started; the running ones end before the pool closes
        finally:
            self._commit(project_id, run)
        return run.report

    def _submit_ahead(
        self,
        pool: ThreadPoolExecutor,
        pending: deque[tuple[int, Future[Prepared]]],
        upcoming: Iterator[int],
        candidates: Sequence[Candidate],
        run: ImportRun,
        ahead: int,
    ) -> None:
        """Give the threads the next files, so that ``ahead`` of them are prepared or being prepared.

        Args:
            pool: the threads.
            pending: the files given and not taken yet, in order (filled here).
            upcoming: the positions of the images not given yet.
            candidates: every file of the import.
            run: the state of the import (its images tell which bytes need no store).
            ahead: how many files to keep given.
        """
        while len(pending) < ahead:
            position = next(upcoming, None)
            if position is None:
                return
            pending.append((position, pool.submit(self._prepare, candidates[position], run.known)))

    def _prepare(self, candidate: Candidate, known: Mapping[str, ImageRecord]) -> Prepared:
        """Hash a file and store it when the project does not have its bytes (runs on a thread of the pool).

        Args:
            candidate: the file.
            known: the images of the project so far (only read).

        Returns:
            Its probe and what the store gave (the failure included, for the job thread to report or raise).
        """
        found = self._probe(candidate)
        if found.refused is not None or found.image_id in known:
            return Prepared(found)
        try:
            return Prepared(found, self._store(candidate.path, found.image_id))
        except Exception as error:
            # the job thread raises or reports it in the order of the files
            return Prepared(found, error)

    def _take(
        self,
        project_id: str,
        candidates: Sequence[Candidate],
        position: int,
        ready: Prepared,
        masks_of: dict[int, list[int]],
        run: ImportRun,
    ) -> None:
        """Record a prepared image, then its masks, and write the index when enough changed.

        Args:
            project_id: the project id.
            candidates: every file of the import.
            position: the position of the image.
            ready: what a thread found and stored for it.
            masks_of: the positions of the masks of each image.
            run: the state of the import.

        Raises:
            DiskFull: if the disk has no space left.
        """
        image_id = self._ingest_one(candidates[position], run, ready)
        if image_id is not None:
            run.report.resolved[position] = image_id
        for mask in masks_of.get(position, []):
            as_image = self._ingest_mask(candidates[mask], image_id, run)
            if as_image is not None:
                run.report.resolved[mask] = as_image
        run.report.taken.append((position, *masks_of.get(position, [])))
        if run.dirty >= batch_size(len(run.known)):
            self._commit(project_id, run)

    def _ingest_one(self, candidate: Candidate, run: ImportRun, ready: Prepared | None = None) -> str | None:
        """Import one file, recording the result in the report of the run.

        Args:
            candidate: the file.
            run: the state of the import.
            ready: what a thread already found and stored for it; None to do it here.

        Returns:
            The id of the image (new or the one it duplicates), or None when the file was refused.

        Raises:
            DiskFull: if the disk has no space left.
        """
        try:
            return self._import_file(candidate, run, ready)
        except ImageRefused as error:
            run.report.refused.append(Refusal(candidate.name, error.code, error.public_params))
            return None

    def _ingest_mask(self, candidate: Candidate, image_id: str | None, run: ImportRun) -> str | None:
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
        kept = next((mask for mask in record.masks if mask.id == mask_id), None)
        if kept is not None:  # an earlier import already kept it; its file comes back when the store lost it
            try:
                self._store_mask(candidate.path, mask_id, kept.ext)
            except ImageRefused:
                pass  # the file left as it was: the mask stays missing, as before this import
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

    def _import_file(self, candidate: Candidate, run: ImportRun, ready: Prepared | None = None) -> str:
        """Add a file to the run as a new image or as a duplicate.

        Args:
            candidate: the file.
            run: the state of the import.
            ready: what a thread already found and stored for it; None to hash and store it here.

        Returns:
            The id of the image: the new one, or the one the file duplicates.

        Raises:
            ImageRefused: if the file cannot be imported.
            DiskFull: if the disk has no space left.
        """
        found = ready.probe if ready is not None else self._probe(candidate)
        if found.refused is not None:
            raise found.refused
        existing = run.known.get(found.image_id)
        if existing is not None and not self.original_path(existing.id, existing.extension).is_file():
            self._restore(existing, candidate, run)
            return found.image_id
        if existing is not None:
            self._duplicate(existing, candidate, run)
            return found.image_id
        stored = ready.stored if ready is not None else None
        if isinstance(stored, Exception):
            raise stored
        info = stored if stored is not None else self._store(candidate.path, found.image_id)
        self._record(candidate, found, info, run)
        return found.image_id

    def _probe(self, candidate: Candidate) -> Probe:
        """Check the type and the size of a file and hash it.

        Args:
            candidate: the file.

        Returns:
            Its id and size, or the refusal (``unsupported_type``, ``empty_file`` or ``unreadable_file``).
        """
        path = candidate.path
        if path.suffix.lower() not in EXTENSIONS:
            return Probe(refused=ImageRefused("unsupported_type"))
        try:
            size = path.stat().st_size
            if size == 0:
                return Probe(refused=ImageRefused("empty_file"))
            return Probe(hash_file(path), size)
        except OSError:
            return Probe(refused=ImageRefused("unreadable_file"))

    def _record(self, candidate: Candidate, found: Probe, info: ImageInfo, run: ImportRun) -> None:
        """Add a stored file to the run as a new image.

        Args:
            candidate: the file.
            found: its id and size.
            info: its size as displayed and its format.
            run: the state of the import.
        """
        run.known[found.image_id] = ImageRecord(
            id=found.image_id,
            name=candidate.name,
            aliases=(),
            extension=info.extension,
            source=candidate.source or str(candidate.path),
            bytes=found.size,
            width=info.width,
            height=info.height,
            added=utc_now(),
            group=candidate.group,
            video=candidate.video,
        )
        run.report.added.append(Added(found.image_id, candidate.name))
        run.dirty += 1

    def _duplicate(self, existing: ImageRecord, candidate: Candidate, run: ImportRun) -> None:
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
        run.report.duplicates.append(
            Duplicate(existing.id, candidate.name, is_new, inner_path(candidate, run.root))
        )

    def _restore(self, existing: ImageRecord, candidate: Candidate, run: ImportRun) -> None:
        """Put back in the store the original of an image the project lists without its file.

        The record stays as it is (its labels, name and task with it); it only gets the folder of the file
        when it had none (an archive keeps only the names), and the name of the file as an alias when it is
        new.

        Args:
            existing: the image the file is the original of.
            candidate: the file.
            run: the state of the import.

        Raises:
            ImageRefused: if the file is not a usable image or changed while it was copied.
            DiskFull: if the disk has no space left.
        """
        self._store(candidate.path, existing.id)
        names = {existing.name, *existing.aliases}
        aliases = existing.aliases if candidate.name in names else (*existing.aliases, candidate.name)
        source = existing.source if existing.folder else candidate.source or str(candidate.path)
        run.known[existing.id] = replace(existing, aliases=aliases, source=source)
        run.report.restored.append(Added(existing.id, candidate.name))
        run.dirty += 1

    def _store(self, path: Path, image_id: str) -> ImageInfo:
        """Put the original in the store (when it is not there yet) and make its thumbnail.

        A picture bigger than the screen-sized view gets that view from the same decoding, so the first open
        in the lightbox does not wait for it.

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
            return read_image(stored, None if thumb.is_file() else thumb, screen=self.screen_path(image_id))
        temp, data = self._copy(path, image_id)
        try:
            # decode the bytes just copied (same bytes as the file, checked by hash): opening a file that was
            # written a moment ago is slow where an antivirus scans new files (about 25 ms against under 1 ms)
            info = read_image(
                io.BytesIO(data) if data is not None else temp, thumb, screen=self.screen_path(image_id)
            )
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
            with os.fdopen(descriptor, "wb") as writer, source.open("rb") as reader:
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
