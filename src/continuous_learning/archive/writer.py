"""Write a whole project into one archive (``.zip``): its files, cleaned of paths, and the manifest.

On request the archive also carries the original images, the weights of the versions (``media.py``) and
the original videos; what was read of each video (``videos/<id>.json``) always goes, so the frames keep
their video.

The files of the whole project (images, tasks, tags, versions...) are read under one hold of the lock of the
project, so they are taken at one moment; the label file and the masks of each image are read after, an image
at a time under short holds, so the app answers meanwhile even for a project of many images (a label written
in between is taken as it is when its image is read). The original videos, large and never changed once kept,
are copied after that hold. The archive is written to ``<name>.part`` and moved to
its name only when it is complete, so a stop, a cancel or a failure never leaves a half archive under the
name chosen; an existing file is never overwritten (``archive_exists``).
"""

import errno
import hashlib
import json
import os
import time
import zipfile
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

from continuous_learning.archive.ahead import in_order
from continuous_learning.archive.contents import (
    VIDEOS,
    WEIGHTS,
    MaskFolders,
    Planned,
    image_of,
    plan_project,
    read_image_files,
)
from continuous_learning.archive.manifest import (
    CHUNK,
    MANIFEST_NAME,
    PROJECT_PREFIX,
    ArchiveEntry,
    Counter,
    Manifest,
    json_object,
)
from continuous_learning.archive.media import (
    IMAGE_MISSING,
    StoredFile,
    read_records,
    read_stored,
    store_files,
    version_weights,
)
from continuous_learning.archive.scrub import Scrubber
from continuous_learning.core.errors_archive import ArchiveExists
from continuous_learning.core.errors_projects import DiskFull
from continuous_learning.core.job_entry import Cancelled
from continuous_learning.core.phases import IMAGES, LABELS, PROJECT_FILES
from continuous_learning.core.storage import JsonObject
from continuous_learning.data.media.image_parallel import AHEAD_PER_WORKER, worker_count
from continuous_learning.ml.catalog.families import Families
from continuous_learning.ml.versions.models import MODELS_FOLDER
from continuous_learning.projects.projects import Projects

PART_SUFFIX = ".part"
HOLD_SECONDS = 0.2  # the longest hold of the lock of the project while the files of images are read


@dataclass(frozen=True)
class ArchiveOptions:
    """What an archive carries besides the labels.

    Attributes:
        images: the original images and their masks (``images/``); without them the archive says they are
            missing.
        weights: the files of the model of each version, with their licences listed in the manifest.
        videos: the original videos (``videos/<id><ext>``); without them the frames keep their video, frame
            and time, but the video itself is not in the archive.
    """

    images: bool = False
    weights: bool = False
    videos: bool = False

    def content(self) -> dict[str, bool]:
        """Say what the archive carries besides the labels, as the manifest and the job record it.

        Returns:
            ``{"images", "weights", "videos"}``.
        """
        return {"images": self.images, "weights": self.weights, "videos": self.videos}


@dataclass
class ExportReport:
    """What an export wrote.

    Attributes:
        counts: the counts of the manifest.
        files: how many files the archive holds besides the manifest.
        size: the size of the archive in bytes.
        skipped: the files of the project left out, by reason.
    """

    counts: dict[str, int] = field(default_factory=dict)
    files: int = 0
    size: int = 0
    skipped: dict[str, int] = field(default_factory=dict)

    def to_json(self) -> JsonObject:
        """Give the report as a job stores it.

        Returns:
            ``{"counts", "files", "bytes", "skipped"}``.
        """
        return {
            "counts": dict(self.counts),
            "files": self.files,
            "bytes": self.size,
            "skipped": dict(self.skipped),
        }


# (done, total, phase) after each file
Progress = Callable[[int, int, str], None]


@dataclass
class ImagePlan:
    """The label files and masks an export writes one image at a time, and its progress.

    Attributes:
        progress: called with (done, total, phase) after each image.
        total: the files of the whole export.
        done: the files written so far.
        counts: the files the plan found per image, in the order of the plan.
    """

    progress: Progress
    total: int
    done: int
    counts: dict[str, int] = field(default_factory=dict)

    def advance(self, count: int) -> None:
        """Count the files of one image as written (as many as the plan found, whatever was there).

        Args:
            count: the files the plan found for the image.
        """
        self.done += count
        self.progress(self.done, self.total, LABELS)


def project_summary(scrubber: Scrubber, project_dir: Path) -> JsonObject:
    """Give what the manifest says about the project itself.

    Args:
        scrubber: the cleaner of the archive.
        project_dir: the project folder.

    Returns:
        ``{"id", "name", "description", "types"}``.
    """
    data = json_object((project_dir / "project.json").read_bytes())
    types = data.get("types", data.get("tasks", ["classification"]))
    summary = {
        "id": data.get("id"),
        "name": data.get("name"),
        "description": data.get("description", ""),
        "types": types,
    }
    return scrubber.object(summary)


def file_bytes(scrubber: Scrubber, planned: Planned, raw: bytes | None = None) -> bytes | None:
    """Read a file of the project as it goes into the archive.

    Args:
        scrubber: the cleaner of the archive.
        planned: the file.
        raw: the bytes of the file when they were read already; read here when None.

    Returns:
        The bytes, JSON cleaned of paths; None when a JSON file cannot be read (it is left out).
    """
    if raw is None:
        raw = planned.path.read_bytes()
    if not planned.is_text:
        return raw
    try:
        if planned.path.suffix.lower() == ".jsonl":
            return scrubber.jsonl_bytes(raw)
        return scrubber.json_bytes(raw)
    except ValueError:
        return None


class ArchiveWriter:
    """Fills one archive: the files of the project, the images, then the manifest.

    Attributes:
        archive: the open ``.zip``.
        manifest: what was written so far.
        scrubber: the cleaner of the JSON files.
        options: what the archive carries besides the labels.
        counter: the counts of the manifest.
        weights: the files of the model written, per version folder (``m<N>``), relative to it.
    """

    def __init__(
        self, archive: zipfile.ZipFile, manifest: Manifest, scrubber: Scrubber, options: ArchiveOptions
    ) -> None:
        self.archive = archive
        self.manifest = manifest
        self.scrubber = scrubber
        self.options = options
        self.counter = Counter()
        self.weights: dict[str, list[str]] = {}

    def put(self, name: str, data: bytes) -> None:
        """Write one file into the archive and list it in the manifest.

        Args:
            name: its name in the archive.
            data: its bytes.
        """
        self.archive.writestr(name, data)
        self.manifest.files.append(ArchiveEntry.of(name, data))

    def put_file(self, name: str, path: Path) -> None:
        """Copy a file into the archive a piece at a time (stored as it is: images and weights hardly shrink).

        Args:
            name: its name in the archive.
            path: the file.
        """
        digest, size = hashlib.sha256(), 0
        info = zipfile.ZipInfo(name)
        info.compress_type = zipfile.ZIP_STORED
        with path.open("rb") as source, self.archive.open(info, "w", force_zip64=True) as target:
            while chunk := source.read(CHUNK):
                digest.update(chunk)
                size += len(chunk)
                target.write(chunk)
        self.manifest.files.append(ArchiveEntry(name, digest.hexdigest(), size))

    def put_stored(self, name: str, data: bytes, sha256: str) -> None:
        """Write bytes already read and hashed into the archive, stored as they are (images hardly shrink).

        Args:
            name: its name in the archive.
            data: its bytes.
            sha256: their SHA-256, in hex.
        """
        info = zipfile.ZipInfo(name)
        info.compress_type = zipfile.ZIP_STORED
        self.archive.writestr(info, data)
        self.manifest.files.append(ArchiveEntry(name, sha256, len(data)))

    def project_file(self, planned: Planned, raw: bytes | None = None) -> None:
        """Write one file of the project folder, or count why it stays out.

        Args:
            planned: the file.
            raw: its bytes when they were read already (a file of weights or a video is never read this way).
        """
        name = PROJECT_PREFIX + planned.relative
        if planned.role == VIDEOS:
            if self.options.videos:
                self.put_file(name, planned.path)
            else:
                self.manifest.skip(VIDEOS)
            return
        if planned.role == WEIGHTS:
            if not self.options.weights:
                self.manifest.skip(WEIGHTS)
                return
            self.put_file(name, planned.path)
            version, inside = planned.relative.split("/", 2)[1:]
            self.weights.setdefault(version, []).append(inside)
            return
        data = file_bytes(self.scrubber, planned, raw)
        if data is None:
            self.manifest.skip("damaged")
            return
        self.counter.see(planned.relative, data)
        self.put(name, data)

    def project_files(
        self, files: list[Planned], progress: Progress, cancelled: Cancelled, total: int, first: int = 0
    ) -> bool:
        """Write files of the whole project (every file of the folder but those of one image).

        Args:
            files: the files, in the order of the plan.
            progress: called with (done, total, phase) after each file.
            cancelled: checked before each file.
            total: the files of the whole export, for the progress.
            first: the files of the export written before these, for the progress.

        Returns:
            False when the export was cancelled.
        """
        for done, planned in enumerate(files, start=first + 1):
            if cancelled():
                return False
            self.project_file(planned)
            progress(done, total, PROJECT_FILES)
        return True

    def image_files(
        self, projects: Projects, project_id: str, images: ImagePlan, cancelled: Cancelled
    ) -> bool:
        """Write the label files and masks of the images, under short holds of the lock of the project.

        Each image is read as it is at that moment, its label with the masks it names; between two holds the
        app answers the requests that wait for the project.

        Args:
            projects: the projects of the workspace.
            project_id: the project.
            images: the images with files, and the progress.
            cancelled: checked before each image.

        Returns:
            False when the export was cancelled.
        """
        project_dir = projects.path_of(project_id)
        masks = MaskFolders(project_dir)
        pending = list(images.counts.items())
        window = (
            worker_count() * AHEAD_PER_WORKER
        )  # the images read at once, a few threads ahead of the writer
        position = 0
        while position < len(pending):
            with projects.lock(project_id):
                ends = time.monotonic() + HOLD_SECONDS
                while position < len(pending):  # one window at least per hold
                    batch = pending[position : position + window]
                    position += len(batch)
                    if not self.write_batch(project_dir, batch, images, cancelled, masks.now()):
                        return False
                    if time.monotonic() >= ends:
                        break
        return True

    def write_batch(
        self,
        project_dir: Path,
        batch: list[tuple[str, int]],
        images: ImagePlan,
        cancelled: Cancelled,
        masks: frozenset[str] | None = None,
    ) -> bool:
        """Write the files of some images: read by a few threads, cleaned and written here in order.

        Args:
            project_dir: the project folder.
            batch: the (image id, files found by the plan) of each image.
            images: the images with files, and the progress.
            cancelled: checked before each image.
            masks: the images with a folder of masks now (``MaskFolders.now``); None looks at the disk.

        Returns:
            False when the export was cancelled.
        """
        read = partial(read_image_files, project_dir, masks=masks)
        for (_, count), files in zip(batch, in_order(read, [image_id for image_id, _ in batch]), strict=True):
            if cancelled():
                return False
            for planned, raw in files:
                self.project_file(planned, raw)
            images.advance(count)
        return True

    def store_files(
        self, files: list[StoredFile], progress: Progress, cancelled: Cancelled, total: int
    ) -> bool:
        """Copy the originals and masks of the images.

        Args:
            files: the files of the store.
            progress: called with (done, total, phase) after each file.
            cancelled: checked before each file.
            total: the files of the whole export, for the progress.

        Returns:
            False when the export was cancelled.
        """
        first = total - len(files)
        for done, read in enumerate(in_order(read_stored, files), start=first + 1):
            if cancelled():
                return False
            if read.state:
                self.manifest.skip(read.state)
            elif read.data is None:
                self.put_file(read.item.name, read.item.path)
            else:
                self.put_stored(read.item.name, read.data, read.sha256)
            progress(done, total, IMAGES)
        return True

    def finish(self, project_dir: Path, families: Families | None) -> None:
        """Write the manifest, the last file of the archive.

        Args:
            project_dir: the project folder (the cards of the versions name their licences).
            families: the catalogue, for a card without licences; the in-tree one when None.
        """
        self.manifest.counts = dict(self.counter.counts)
        if self.weights:
            catalogue = families or Families()
            self.manifest.weights = [
                version_weights(project_dir / MODELS_FOLDER / version, files, catalogue)
                for version, files in sorted(self.weights.items(), key=lambda item: int(item[0][1:]))
            ]
        text = json.dumps(self.manifest.to_json(), ensure_ascii=False, indent=2) + "\n"
        self.archive.writestr(MANIFEST_NAME, text.encode("utf-8"))


def no_progress(done: int, total: int, phase: str) -> None:
    """Ignore the progress of an export (the default).

    Args:
        done: files done.
        total: files in all.
        phase: the step of the export.
    """


def never_cancelled() -> bool:
    """Never ask an export to stop (the default).

    Returns:
        False.
    """
    return False


def fill(
    writer: ArchiveWriter,
    projects: Projects,
    project_id: str,
    progress: Progress,
    cancelled: Cancelled,
) -> bool:
    """Write the files of the whole project under the lock of the project, then the images.

    Args:
        writer: the writer of the open archive.
        projects: the projects of the workspace.
        project_id: the project.
        progress: called with (done, total, phase) after each file.
        cancelled: checked before each file.

    Returns:
        False when the export was cancelled.
    """
    project_dir = projects.path_of(project_id)
    files: list[StoredFile] = []
    with projects.lock(project_id):
        plan = plan_project(project_dir)
        for reason, count in plan.skipped.items():
            writer.manifest.skip(reason, count)
        if writer.options.images:
            files, missing = store_files(read_records(project_dir), projects.workspace.root)
            writer.manifest.skip(IMAGE_MISSING, missing)
        total = len(plan.files) + len(files)
        shared = [p for p in plan.files if image_of(p.relative) is None and p.role != VIDEOS]
        if not writer.project_files(shared, progress, cancelled, total):
            return False
    videos = [planned for planned in plan.files if planned.role == VIDEOS]  # kept once, never changed
    if not writer.project_files(videos, progress, cancelled, total, len(shared)):
        return False
    images = ImagePlan(progress, total, len(shared) + len(videos))
    for planned in plan.files:
        image_id = image_of(planned.relative)
        if image_id is not None:
            images.counts[image_id] = images.counts.get(image_id, 0) + 1
    if not writer.image_files(projects, project_id, images, cancelled):
        return False
    return writer.store_files(files, progress, cancelled, total)


def claim(target: Path) -> None:
    """Create the archive file empty, failing when it exists, so no other file is ever overwritten.

    Args:
        target: the ``.zip`` about to be moved into place.

    Raises:
        ArchiveExists: if a file of that name exists.
    """
    try:
        target.open("xb").close()
    except FileExistsError as error:
        raise ArchiveExists(str(target)) from error


def write_archive(
    projects: Projects,
    project_id: str,
    target: Path,
    options: ArchiveOptions | None = None,
    progress: Progress = no_progress,
    cancelled: Cancelled = never_cancelled,
    families: Families | None = None,
) -> ExportReport | None:
    """Write a project into one archive.

    Args:
        projects: the projects of the workspace.
        project_id: the project to export.
        target: the ``.zip`` to write; it must not exist.
        options: what the archive carries besides the labels; labels only when None.
        progress: called with (done, total, phase) after each file; phases ``project_files``, ``labels``,
            ``images``.
        cancelled: checked before each file; when it says True nothing is left on disk.
        families: the catalogue of families, for the licences of a version whose card lacks them.

    Returns:
        What was written, or None when the export was cancelled.

    Raises:
        ProjectNotFound: if there is no such project.
        ArchiveExists: if the target already exists.
        DiskFull: if the disk fills up while the archive is written (it is then removed).
        OSError: if the archive cannot be written otherwise (it is then removed).
    """
    chosen = options or ArchiveOptions()
    project_dir = projects.path_of(projects.get(project_id).id)
    if target.exists():
        raise ArchiveExists(str(target))
    part = target.with_name(target.name + PART_SUFFIX)
    scrubber = Scrubber()
    manifest = Manifest(project_summary(scrubber, project_dir))
    manifest.content = chosen.content()
    try:
        with zipfile.ZipFile(part, "w", zipfile.ZIP_DEFLATED) as archive:
            writer = ArchiveWriter(archive, manifest, scrubber, chosen)
            finished = fill(writer, projects, project_id, progress, cancelled)
            if finished:
                writer.finish(project_dir, families)
        if not finished:
            part.unlink(missing_ok=True)
            return None
        claim(target)
        try:
            os.replace(part, target)
        except BaseException:
            target.unlink(missing_ok=True)  # the empty file this export claimed
            raise
    except OSError as error:
        part.unlink(missing_ok=True)
        if error.errno == errno.ENOSPC:
            raise DiskFull(target) from error
        raise
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    return ExportReport(manifest.counts, len(manifest.files), target.stat().st_size, dict(manifest.skipped))
