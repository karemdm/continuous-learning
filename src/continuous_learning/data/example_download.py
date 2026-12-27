"""Download and unpack an example project: only with consent, checked against the pinned archive.

The archive of an example (``examples.py``) is downloaded to ``<workspace>/cache/examples/<id>/`` only when
the person agreed (``consent``), checked against the pinned size and SHA-256, and only the images of the
chosen folder are unpacked, with their class folders; the pinned ``unlabeled`` images go into
``_unlabeled``. A detection example keeps its images folder and, for the labelled images only, their
Pascal VOC files. Then ``folder_of`` gives the folder the import reads.

A cancel stops between two chunks and deletes the partial file. An archive that is not the pinned one, or that
holds unsafe names or too much, is deleted and the example stays not downloaded.
"""

import json
import shutil
import urllib.error
import zipfile
from functools import partial
from pathlib import Path, PurePosixPath

from continuous_learning.core.download import DownloadCancelled, stream_download
from continuous_learning.core.errors_install import (
    ExampleConsentRequired,
    ExampleDownloadFailed,
    ExampleInvalid,
)
from continuous_learning.core.job import Job
from continuous_learning.core.job_entry import Cancelled, JobContext, Progress
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.storage import JsonObject, replace_file
from continuous_learning.data.examples import Example, ExampleError
from continuous_learning.data.importing.classification.labeled_names import UNLABELED_NAME
from continuous_learning.projects.project_models import DETECTION

EXAMPLES_FOLDER = Path("cache") / "examples"
DATA = "data"
READY = "ready.json"
PART = ".part"
IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})
VOC_SUFFIX = ".xml"
MAX_FILES = 5_000
MAX_UNPACKED = 200_000_000  # bytes the chosen entries may unpack to: a pinned archive never comes near it


def example_root(workspace_root: Path, example: Example) -> Path:
    """Give where an example is kept.

    Args:
        workspace_root: the workspace.
        example: the example.

    Returns:
        ``<workspace>/cache/examples/<id>``.
    """
    return workspace_root / EXAMPLES_FOLDER / example.id


def folder_of(workspace_root: Path, example: Example) -> Path:
    """Give the folder of the classes of an example (what the labelled import reads).

    Args:
        workspace_root: the workspace.
        example: the example.

    Returns:
        ``<workspace>/cache/examples/<id>/data/<folder>``.
    """
    return example_root(workspace_root, example) / DATA / Path(*PurePosixPath(example.folder).parts)


def is_ready(workspace_root: Path, example: Example) -> bool:
    """Tell whether the images of an example are downloaded and unpacked.

    Args:
        workspace_root: the workspace.
        example: the example.

    Returns:
        True when the marker written after the unpack is there and the class folder exists.
    """
    return (example_root(workspace_root, example) / READY).is_file() and folder_of(
        workspace_root, example
    ).is_dir()


def _wanted(info: zipfile.ZipInfo, folder: str) -> PurePosixPath | None:
    """Decide whether an entry of the archive is an image or a VOC file in a sub-folder of the chosen folder.

    Args:
        info: the entry.
        folder: the folder of the classes.

    Returns:
        The path of the entry, or None when it is to be left out.

    Raises:
        ExampleError: if the path leaves the archive.
    """
    path = PurePosixPath(info.filename)
    if info.is_dir():
        return None
    if (
        path.is_absolute()
        or ".." in path.parts
        or "\\" in info.filename
        or any(":" in part for part in path.parts)
    ):
        raise ExampleError("archive", "an entry leaves the folder")
    inside = path.is_relative_to(PurePosixPath(folder)) and len(path.relative_to(folder).parts) == 2
    return path if inside and path.suffix.lower() in IMAGE_SUFFIXES | {VOC_SUFFIX} else None


def _box_target(inner: PurePosixPath, example: Example) -> PurePosixPath | None:
    """Give where a file of a detection example is unpacked: images, VOC files of labelled images, or neither.

    Args:
        inner: the entry inside the folder (``sub-folder/file``).
        example: the detection example.

    Returns:
        ``images/file`` for a labelled image (every image when none is pinned), ``_unlabeled/file`` for a
        pinned unlabelled one, ``annotations/file`` for the VOC file of a labelled image; None otherwise.
    """
    pinned = bool(example.labeled or example.unlabeled)
    image = inner.suffix.lower() in IMAGE_SUFFIXES
    if inner.parent.name == example.images_folder and image:
        if inner.name in example.unlabeled:
            return PurePosixPath(UNLABELED_NAME, inner.name)
        return inner if not pinned or inner.name in example.labeled else None
    if inner.parent.name == example.annotations_folder and inner.suffix.lower() == VOC_SUFFIX:
        stems = {PurePosixPath(name).stem for name in example.labeled}
        return inner if not pinned or inner.stem in stems else None
    return None


def _target(path: PurePosixPath, example: Example) -> PurePosixPath | None:
    """Give where a file of the chosen folder is unpacked, inside that folder.

    Args:
        path: the entry in the archive.
        example: the example.

    Returns:
        ``class/file`` for every image, or for a pinned labelled one; ``_unlabeled/file`` for a pinned
        unlabelled one; None for an image the example does not pin or a VOC file of a classification
        example. A detection example is ruled by ``_box_target``.
    """
    if example.type == DETECTION:
        return _box_target(path.relative_to(example.folder), example)
    if path.suffix.lower() not in IMAGE_SUFFIXES:
        return None
    inner = path.relative_to(example.folder).as_posix()
    if inner in example.unlabeled:
        return PurePosixPath(UNLABELED_NAME, path.name)
    if not (example.labeled or example.unlabeled) or inner in example.labeled:
        return PurePosixPath(inner)
    return None


def unpack(archive: Path, target: Path, example: Example) -> int:
    """Unpack the images of the class folders of an archive.

    Args:
        archive: the zip file.
        target: an empty folder to fill.
        example: the example (its ``folder`` says which entries to take).

    Returns:
        How many images were written (a VOC file is not counted).

    Raises:
        ExampleError: if an entry leaves the folder, the archive holds too much, or it is not a zip.
    """
    try:
        with zipfile.ZipFile(archive) as bundle:
            found = [(info, path) for info in bundle.infolist() if (path := _wanted(info, example.folder))]
            chosen = [(info, place) for info, path in found if (place := _target(path, example))]
            if len(chosen) > MAX_FILES or sum(info.file_size for info, _ in chosen) > MAX_UNPACKED:
                raise ExampleError("archive", "holds too much")
            for info, place in chosen:
                destination = target.joinpath(*PurePosixPath(example.folder).parts, *place.parts)
                destination.parent.mkdir(parents=True, exist_ok=True)
                with bundle.open(info) as source, destination.open("wb") as handle:
                    shutil.copyfileobj(source, handle)
    except zipfile.BadZipFile as error:
        raise ExampleError("archive", "is not a zip file") from error
    return sum(1 for _, place in chosen if place.suffix.lower() in IMAGE_SUFFIXES)


def _finish(workspace_root: Path, part: Path, example: Example) -> Path:
    """Unpack a verified archive, check what came out and mark the example ready.

    Args:
        workspace_root: the workspace.
        part: the verified archive.
        example: the example.

    Returns:
        The folder of the classes.

    Raises:
        ExampleInvalid: if the archive cannot be unpacked or does not hold the images and classes expected
            (everything is deleted then).
    """
    root = example_root(workspace_root, example)
    staging = root / (DATA + PART)
    try:
        count = unpack(part, staging, example)
        found = sorted(item.name for item in (staging / Path(*PurePosixPath(example.folder).parts)).iterdir())
    except (ExampleError, OSError) as error:
        shutil.rmtree(root, ignore_errors=True)
        raise ExampleInvalid(example.id) from error
    if count != example.images or found != example.folders:
        shutil.rmtree(root, ignore_errors=True)
        raise ExampleInvalid(example.id)
    part.unlink(missing_ok=True)
    staging.rename(root / DATA)
    marker = root / (READY + PART)
    marker.write_text(
        json.dumps({"id": example.id, "sha256": example.sha256, "images": count}), encoding="utf-8"
    )
    replace_file(marker, root / READY)
    return folder_of(workspace_root, example)


def ensure_example(
    workspace_root: Path,
    example: Example,
    consent: bool,
    progress: Progress,
    cancelled: Cancelled,
    url: str | None = None,
) -> Path:
    """Make the images of an example available, downloading them when allowed.

    Args:
        workspace_root: the workspace.
        example: the example.
        consent: whether the person agreed to the download.
        progress: called with the bytes received and the size.
        cancelled: tells whether the job was cancelled.
        url: another address for the archive (tests give a local server); None takes the catalogue's.

    Returns:
        The folder of the classes.

    Raises:
        ExampleConsentRequired: if a download is needed without consent.
        ExampleDownloadFailed: if the network or the disk failed.
        ExampleInvalid: if the archive is not the pinned file or does not hold the classes of the catalogue.
        DownloadCancelled: if the job was cancelled during the download.
    """
    if is_ready(workspace_root, example):
        return folder_of(workspace_root, example)
    if not consent:
        raise ExampleConsentRequired(example.id, example.licence, example.source, example.bytes)
    root = example_root(workspace_root, example)
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True)
    part = root / (example.file + PART)
    try:
        received, sha256 = stream_download(url or example.url, part, example.bytes, progress, cancelled)
    except DownloadCancelled:
        shutil.rmtree(root, ignore_errors=True)
        raise
    except (OSError, urllib.error.URLError) as error:
        shutil.rmtree(root, ignore_errors=True)
        raise ExampleDownloadFailed(example.id, str(getattr(error, "reason", error))) from error
    if received != example.bytes or sha256 != example.sha256:
        shutil.rmtree(root, ignore_errors=True)
        raise ExampleInvalid(example.id)
    return _finish(workspace_root, part, example)


EXAMPLE_DOWNLOAD = "example_download"


def run_example_download(
    workspace_root: Path, example: Example, consent: bool, url: str | None, context: JobContext
) -> JsonObject:
    """Run the job (the function the scheduler calls).

    Args:
        workspace_root: the workspace.
        example: the example.
        consent: whether the person agreed to the download.
        url: another address for the archive, or None for the catalogue's.
        context: the job context (progress in bytes, cancel).

    Returns:
        ``{example, cancelled}``.
    """
    try:
        ensure_example(
            workspace_root,
            example,
            consent,
            lambda done, total: context.progress(done, total, "bytes"),
            context.cancelled,
            url,
        )
    except DownloadCancelled:
        return {"example": example.id, "cancelled": True}
    return {"example": example.id, "cancelled": False}


def submit_example_download(
    scheduler: Scheduler, workspace_root: Path, example: Example, consent: bool, url: str | None = None
) -> Job:
    """Queue the download of an example, unless it is already downloading.

    Args:
        scheduler: the job queue.
        workspace_root: the workspace.
        example: the example.
        consent: whether the person agreed to the download.
        url: another address for the archive (tests give a local server).

    Returns:
        The job waiting or running for the example, or the new ``example_download`` job on the light lane.

    Raises:
        ExampleConsentRequired: if a download is needed without consent (nothing is queued).
    """
    params: dict[str, str | int] = {"example": example.id}
    active = scheduler.find_active(EXAMPLE_DOWNLOAD, None, params)
    if active is not None:
        return active
    if not consent and not is_ready(workspace_root, example):
        raise ExampleConsentRequired(example.id, example.licence, example.source, example.bytes)
    run = partial(run_example_download, workspace_root, example, consent, url)
    return scheduler.submit_once(EXAMPLE_DOWNLOAD, run, None, params)
