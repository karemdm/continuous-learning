"""Example projects: a small public dataset offered from the app, downloaded only with consent.

The catalogue is a set of static files ``ml/examples/<id>.json`` (next to the family manifests): where the
archive is, its ``sha256`` and ``bytes``, its ``licence``, its ``source`` and which folder of the archive
holds the classes (one folder per class). Nothing is inside the installed package except these small files:
the archive is downloaded to ``<workspace>/cache/examples/<id>/`` only when the person agreed (``consent``),
checked against the pinned size and SHA-256, and only the images of the chosen folder are unpacked, with
their class folders. Then ``folder_of`` gives the folder the labelled import reads.

An entry can pin the images it keeps: ``labeled`` (``class/file`` inside the folder) keep their class, and
``unlabeled`` are unpacked into ``_unlabeled``, imported with no label so the person has images to label and
suggestions to review. The pinned images hold no near-copies of each other, so the images that teach and the
ones kept to measure never share a near-copy group.

A cancel stops between two chunks and deletes the partial file. An archive that is not the pinned one, or that
holds unsafe names or too much, is deleted and the example stays not downloaded.
"""

import json
import logging
import shutil
import urllib.error
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path, PurePosixPath
from typing import Any

from continuous_learning.core.errors import LANGUAGES
from continuous_learning.core.errors_install import (
    ExampleConsentRequired,
    ExampleDownloadFailed,
    ExampleInvalid,
    ExampleNotFound,
)
from continuous_learning.core.scheduler import Job, JobContext, Scheduler
from continuous_learning.core.storage import JsonObject, replace_file
from continuous_learning.data.importing.classification.labeled_names import UNLABELED_NAME
from continuous_learning.ml.catalog.weights import Cancelled, DownloadCancelled, Progress, stream_download
from continuous_learning.paths import EXAMPLES_DIR

LOGGER = logging.getLogger(__name__)

EXAMPLES_FOLDER = Path("cache") / "examples"
DATA = "data"
READY = "ready.json"
PART = ".part"
IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})
MAX_FILES = 5_000
MAX_UNPACKED = 200_000_000  # bytes the chosen entries may unpack to: a pinned archive never comes near it
HEX64 = 64


class ExampleError(Exception):
    """An example file or archive breaks the contract.

    Args:
        field: the field at fault.
        reason: what is wrong, in English.
    """

    def __init__(self, field: str, reason: str) -> None:
        super().__init__(f"{field}: {reason}")
        self.field = field
        self.reason = reason


@dataclass(frozen=True)
class Example:
    """One example project of the catalogue.

    Attributes:
        id: the stable id (also the file name).
        type: the annotation type of the project it makes (``classification``).
        name: its name per language.
        description: what it is, per language.
        author: who made the dataset.
        source: where the dataset is published.
        licence: its licence.
        licence_url: the text of the licence.
        url: the address of the archive.
        file: the file name of the archive.
        sha256: the SHA-256 of the archive.
        bytes: the size of the archive.
        folder: the folder inside the archive whose sub-folders are the classes.
        images: how many images the example keeps (``labeled`` and ``unlabeled`` when it pins them).
        classes: the names of the class folders.
        labeled: the images kept with their class (``class/file``), empty for every image of the folder.
        unlabeled: the images kept with no label (``class/file``), unpacked into ``_unlabeled``.
        teach: how many labelled images of each class teach (0 for all); the rest is kept to measure.
    """

    id: str
    type: str
    name: dict[str, str]
    description: dict[str, str]
    author: str
    source: str
    licence: str
    licence_url: str
    url: str
    file: str
    sha256: str
    bytes: int
    folder: str
    images: int
    classes: tuple[str, ...]
    labeled: tuple[str, ...] = ()
    unlabeled: tuple[str, ...] = ()
    teach: int = 0

    @property
    def teach_per_class(self) -> int | None:
        """Give how many labelled images of each class teach (the rest measure).

        Returns:
            ``teach``, or None when every labelled image teaches.
        """
        return self.teach or None

    @property
    def folders(self) -> list[str]:
        """Give the folders the unpacked example holds.

        Returns:
            The classes, sorted, with ``_unlabeled`` when the example keeps images with no label.
        """
        return sorted([*self.classes, *([UNLABELED_NAME] if self.unlabeled else [])])


def _text(data: dict[str, Any], key: str) -> str:
    """Read a required, non-empty text.

    Args:
        data: the JSON object.
        key: the field.

    Returns:
        The text.

    Raises:
        ExampleError: if it is missing, not a text or empty.
    """
    value = data.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ExampleError(key, "missing or not a text")
    return value


def _per_language(data: dict[str, Any], key: str) -> dict[str, str]:
    """Read a text per language.

    Args:
        data: the JSON object.
        key: the field.

    Returns:
        The text of each language.

    Raises:
        ExampleError: if a language is missing.
    """
    block = data.get(key)
    if not isinstance(block, dict) or not all(
        isinstance(block.get(lang), str) and block[lang] for lang in LANGUAGES
    ):
        raise ExampleError(key, f"needs a text in {', '.join(LANGUAGES)}")
    return {lang: str(block[lang]) for lang in LANGUAGES}


def _count(data: dict[str, Any], key: str) -> int:
    """Read a required positive whole number.

    Args:
        data: the JSON object.
        key: the field.

    Returns:
        The number.

    Raises:
        ExampleError: if it is missing, not a whole number or below 1.
    """
    value = data.get(key)
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ExampleError(key, "must be a positive whole number")
    return value


def _teach(data: dict[str, Any]) -> int:
    """Read the optional number of labelled images per class that teach.

    Args:
        data: the JSON object.

    Returns:
        The number (0 when every labelled image teaches).

    Raises:
        ExampleError: if it is not a whole number from 0.
    """
    value = data.get("teach", 0)
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ExampleError("teach", "must be a whole number from 0")
    return value


def _pinned(data: dict[str, Any], key: str, classes: Sequence[str]) -> tuple[str, ...]:
    """Read an optional list of pinned images, each ``class/file`` inside the folder.

    Args:
        data: the JSON object.
        key: ``labeled`` or ``unlabeled``.
        classes: the class folders.

    Returns:
        The paths (empty when the field is not given).

    Raises:
        ExampleError: if it is not a list of distinct paths of a class folder and a plain file name.
    """
    value = data.get(key, [])
    if not isinstance(value, list) or len(set(map(str, value))) != len(value):
        raise ExampleError(key, "must be a list of distinct paths")
    for item in value:
        parts = item.split("/") if isinstance(item, str) else []
        if len(parts) != 2 or parts[0] not in classes or not parts[1] or parts[1].startswith("."):
            raise ExampleError(key, "each path is a class folder and a file name")
    return tuple(value)


def validate_example(data: Any, path: Path) -> Example:
    """Check an example file against the contract.

    Args:
        data: the parsed file.
        path: the file (its stem must be the id).

    Returns:
        The example.

    Raises:
        ExampleError: at the first field that breaks the contract.
    """
    if not isinstance(data, dict):
        raise ExampleError("example", "is not a JSON object")
    example_id = _text(data, "id")
    if example_id != path.stem:
        raise ExampleError("id", f"differs from the file name {path.name}")
    sha256 = _text(data, "sha256")
    if len(sha256) != HEX64 or any(char not in "0123456789abcdef" for char in sha256):
        raise ExampleError("sha256", "must be 64 hex digits")
    classes = data.get("classes")
    if (
        not isinstance(classes, list)
        or len(classes) < 2
        or not all(isinstance(item, str) and item for item in classes)
    ):
        raise ExampleError("classes", "needs at least two names")
    for key in ("url", "source", "licence_url"):
        if not _text(data, key).startswith("https://"):
            raise ExampleError(key, "must be an https address")
    name = _text(data, "file")
    if "/" in name or "\\" in name or name.startswith("."):
        raise ExampleError("file", "must be a plain file name")
    folder = PurePosixPath(_text(data, "folder"))
    if folder.is_absolute() or ".." in folder.parts or "\\" in str(folder):
        raise ExampleError("folder", "must be a relative folder inside the archive")
    names = tuple(str(item) for item in classes)
    labeled, unlabeled = _pinned(data, "labeled", names), _pinned(data, "unlabeled", names)
    if (labeled or unlabeled) and len(labeled) + len(unlabeled) != _count(data, "images"):
        raise ExampleError("images", "must count the pinned images")
    return Example(
        id=example_id,
        type=_text(data, "type"),
        name=_per_language(data, "name"),
        description=_per_language(data, "description"),
        author=_text(data, "author"),
        source=_text(data, "source"),
        licence=_text(data, "licence"),
        licence_url=_text(data, "licence_url"),
        url=_text(data, "url"),
        file=name,
        sha256=sha256,
        bytes=_count(data, "bytes"),
        folder=str(folder),
        images=_count(data, "images"),
        classes=names,
        labeled=labeled,
        unlabeled=unlabeled,
        teach=_teach(data),
    )


@dataclass
class Examples:
    """The catalogue of example projects read from a folder (the in-tree ``ml/examples`` by default).

    Attributes:
        roots: folders whose ``*.json`` files are examples.
        examples: the valid examples by id.
        damaged: the files whose content is invalid, with the reason.
    """

    roots: Sequence[Path] = (EXAMPLES_DIR,)
    examples: dict[str, Example] = field(default_factory=dict)
    damaged: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.reload()

    def reload(self) -> None:
        """Read every example file again."""
        self.examples, self.damaged = {}, {}
        for root in self.roots:
            for path in sorted(root.glob("*.json")):
                try:
                    example = validate_example(json.loads(path.read_text(encoding="utf-8")), path)
                except (OSError, ValueError, ExampleError) as error:
                    LOGGER.warning("example %s is damaged: %s", path.name, error)
                    self.damaged[path.stem] = str(error)
                    continue
                self.examples[example.id] = example

    def get(self, example_id: str) -> Example:
        """Find an example.

        Args:
            example_id: its id.

        Returns:
            The example.

        Raises:
            ExampleNotFound: if no valid example has the id.
        """
        example = self.examples.get(example_id)
        if example is None:
            raise ExampleNotFound(example_id)
        return example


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
    """Decide whether an entry of the archive is an image in a class folder of the chosen folder.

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
    if path.is_absolute() or ".." in path.parts or "\\" in info.filename or ":" in path.parts[0]:
        raise ExampleError("archive", "an entry leaves the folder")
    inside = path.is_relative_to(PurePosixPath(folder)) and len(path.relative_to(folder).parts) == 2
    return path if inside and path.suffix.lower() in IMAGE_SUFFIXES else None


def _target(path: PurePosixPath, example: Example) -> PurePosixPath | None:
    """Give where an image of a class folder is unpacked, inside the folder of the classes.

    Args:
        path: the entry in the archive.
        example: the example.

    Returns:
        ``class/file`` for every image, or for a pinned labelled one; ``_unlabeled/file`` for a pinned
        unlabelled one; None for an image the example does not pin.
    """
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
        How many images were written.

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
    return len(chosen)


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
    return scheduler.submit(EXAMPLE_DOWNLOAD, run, None, params)
