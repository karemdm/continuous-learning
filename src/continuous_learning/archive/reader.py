"""Read a project archive and check it completely before anything is written.

``read_manifest`` is quick (it reads only the manifest) and lets a request refuse a wrong file at once;
``verify`` reads every file once more and compares it with the manifest. Nothing is written by either: a
refused archive changes nothing.

An archive is refused when:

- it is not a ``.zip``, has no ``manifest.json``, the manifest is not of a project archive, it has no
  ``project/project.json``, or a name inside could leave its folder (``..``, an absolute or drive path, a
  backslash), or it lists a file an export never writes: an image or mask not named ``<id><ext>`` with an
  image extension right under ``images/`` or ``images/masks/``, or a project file of another kind or in
  another folder than the export keeps (``archive_invalid``);
- its ``format_version`` is newer than this version reads (``archive_newer_format``, with ``found`` and
  ``supported``);
- a file listed is missing, a file is not listed or cannot be inflated, a hash or a size does not match, or
  an image or mask is not named after the hash of its bytes (``archive_damaged``, with the name inside the
  archive).
"""

import hashlib
import json
import re
import zipfile
import zlib
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from continuous_learning.archive.contents import (
    CACHE_FOLDERS,
    DATA_SUFFIXES,
    PROJECT_FOLDERS,
    file_reason,
    is_video,
    version_of,
)
from continuous_learning.archive.manifest import (
    ARCHIVE_FORMAT,
    ARCHIVE_FORMAT_VERSION,
    CHUNK,
    MANIFEST_NAME,
    PROJECT_PREFIX,
    ArchiveEntry,
)
from continuous_learning.archive.media import IMAGES_PREFIX, MASKS_PREFIX
from continuous_learning.core.errors_archive import ArchiveDamaged, ArchiveInvalid, ArchiveNewerFormat
from continuous_learning.core.errors_data import FileNotFound
from continuous_learning.core.job_entry import Cancelled, Progress
from continuous_learning.core.storage import JsonObject
from continuous_learning.projects.image_records import EXTENSIONS, ID_LENGTH, ID_PATTERN

PROJECT_FILE_NAME = PROJECT_PREFIX + "project.json"
# A drive or a stream (``:``), a backslash, and a part that ends with a dot or a space: ``.``, ``..`` and a
# name Windows would write without them (``card.json.`` becomes ``card.json``)
_UNSAFE_PART = re.compile(r"[:\\]|[. ]$")
# A Windows device name, with or without an extension, in any case: Windows opens the device, not a file
_DEVICE_PART = re.compile(r"(?:con|prn|aux|nul|com[1-9]|lpt[1-9])(?:\..*)?$", re.IGNORECASE)
# Largest manifest read, in bytes: about 150 bytes per listed file, room for hundreds of thousands of files,
# while a tiny archive whose manifest inflates to gigabytes is refused before it is read.
MANIFEST_MAX = 64 * 1024 * 1024
# The kinds of file the model of a version is written in, under ``models/m<N>/``, besides the data kinds
MODEL_SUFFIXES = DATA_SUFFIXES | frozenset({".pt", ".pth", ".onnx", ".safetensors", ".bin", ".ckpt", ".yaml"})


@dataclass(frozen=True)
class ArchiveManifest:
    """The manifest of an archive, checked.

    Attributes:
        data: the whole manifest.
        files: the files it lists, by name.
    """

    data: JsonObject
    files: dict[str, ArchiveEntry]

    @property
    def project(self) -> JsonObject:
        """Give what the manifest says about the project.

        Returns:
            ``{"id", "name", "description", "types"}`` (empty when missing).
        """
        project = self.data.get("project")
        return project if isinstance(project, dict) else {}

    @property
    def has_images(self) -> bool:
        """Tell whether the archive carries the original images.

        Returns:
            ``content.images`` of the manifest.
        """
        content = self.data.get("content")
        return bool(content.get("images")) if isinstance(content, dict) else False


def safe_name(name: str) -> bool:
    """Tell whether a name inside an archive stays inside the folder it is extracted to.

    Args:
        name: the name, with ``/``.

    Returns:
        False for an absolute name, an empty part, ``.`` or ``..``, a drive or a backslash, or a part that
        ends with a dot or a space, or a Windows device name (``CON``, ``NUL.txt``, ``com1``).
    """
    if not name or name.startswith("/"):
        return False
    parts = name.split("/")
    return all(part and not _UNSAFE_PART.search(part) and not _DEVICE_PART.match(part) for part in parts)


def entry_of(item: object, path: Path) -> ArchiveEntry:
    """Read one file of the manifest's list.

    Args:
        item: the JSON object of the list.
        path: the archive, for the error.

    Returns:
        The entry.

    Raises:
        ArchiveInvalid: if the item has not the expected shape or its name is not safe.
    """
    if not isinstance(item, dict):
        raise ArchiveInvalid(str(path))
    name, digest, size = item.get("path"), item.get("sha256"), item.get("bytes")
    if (
        not isinstance(name, str)
        or not isinstance(digest, str)
        or type(size) is not int
        or not safe_name(name)
    ):
        raise ArchiveInvalid(str(path))
    if not exported_name(name):
        raise ArchiveInvalid(str(path))
    return ArchiveEntry(name, digest, size)


def exported_name(name: str) -> bool:
    """Tell whether a name of the manifest is one an export writes, so an import never plants other files.

    Args:
        name: a safe name of the archive, with ``/``.

    Returns:
        True for an image or a mask named ``<id><ext>`` (an image extension) right under ``images/`` or
        ``images/masks/``, and for a project file the export keeps: at the top of the project or in one of
        its folders (``PROJECT_FOLDERS``), not in a cache folder, not a log, a
        temporary or a worker file, and of a data kind (``.json``, ``.png``, ``.npz``...) or, under
        ``models/m<N>/``, of a model kind (``.pt``, ``.onnx``, ``.safetensors``...), or an original video
        right under ``videos/``.
    """
    if name.startswith(IMAGES_PREFIX):
        file_name = name.removeprefix(MASKS_PREFIX).removeprefix(IMAGES_PREFIX)
        stem, dot, suffix = file_name.rpartition(".")
        return bool(dot) and bool(ID_PATTERN.match(stem)) and f".{suffix}" in EXTENSIONS
    if not name.startswith(PROJECT_PREFIX):
        return False
    path = PurePosixPath(name.removeprefix(PROJECT_PREFIX))
    folders = path.parts[:-1]
    if folders and folders[0] not in PROJECT_FOLDERS:
        return False
    if CACHE_FOLDERS.intersection(folders) or file_reason(Path(path)) is not None:
        return False
    if is_video(path.parts):
        return True
    kinds = MODEL_SUFFIXES if version_of(path.parts) is not None else DATA_SUFFIXES
    return path.suffix.lower() in kinds


def parse_manifest(raw: bytes, path: Path) -> ArchiveManifest:
    """Check the manifest of an archive.

    Args:
        raw: the bytes of ``manifest.json``.
        path: the archive, for the errors.

    Returns:
        The manifest.

    Raises:
        ArchiveInvalid: if it is not the manifest of a project archive.
        ArchiveNewerFormat: if its format is newer than this version reads.
    """
    try:
        data = json.loads(raw.decode("utf-8"))
    except (ValueError, RecursionError) as error:
        raise ArchiveInvalid(str(path)) from error
    if not isinstance(data, dict) or data.get("format") != ARCHIVE_FORMAT:
        raise ArchiveInvalid(str(path))
    version = data.get("format_version")
    if type(version) is not int or version < 1:
        raise ArchiveInvalid(str(path))
    if version > ARCHIVE_FORMAT_VERSION:
        raise ArchiveNewerFormat(version, ARCHIVE_FORMAT_VERSION)
    listed = data.get("files")
    if not isinstance(listed, list):
        raise ArchiveInvalid(str(path))
    files = {entry.path: entry for entry in (entry_of(item, path) for item in listed)}
    if PROJECT_FILE_NAME not in files or len(files) != len(listed) or not well_shaped(data):
        raise ArchiveInvalid(str(path))
    return ArchiveManifest(data, files)


def well_shaped(data: JsonObject) -> bool:
    """Tell whether the parts of a manifest the import uses have the shape it expects.

    Args:
        data: the manifest.

    Returns:
        True when ``project`` is an object whose ``types`` (when given) is a list of names, and ``skipped``
        (when given) is an object of whole numbers.
    """
    project = data.get("project", {})
    if not isinstance(project, dict):
        return False
    types = project.get("types")
    if types is not None and not (isinstance(types, list) and all(isinstance(item, str) for item in types)):
        return False
    skipped = data.get("skipped", {})
    return isinstance(skipped, dict) and all(type(value) is int for value in skipped.values())


def open_zip(path: Path) -> zipfile.ZipFile:
    """Open an archive for reading.

    Args:
        path: the ``.zip``.

    Returns:
        The open archive (the caller closes it).

    Raises:
        FileNotFound: if there is no such file.
        ArchiveInvalid: if it is not a ``.zip``.
    """
    if not path.is_file():
        raise FileNotFound(str(path))
    try:
        return zipfile.ZipFile(path)
    except (zipfile.BadZipFile, OSError) as error:
        raise ArchiveInvalid(str(path)) from error


def read_manifest(path: Path) -> ArchiveManifest:
    """Read and check the manifest of an archive, without reading its other files.

    Args:
        path: the ``.zip``.

    Returns:
        The manifest.

    Raises:
        FileNotFound: if there is no such file.
        ArchiveInvalid: if it is not a project archive, or its manifest is larger than ``MANIFEST_MAX``.
        ArchiveNewerFormat: if its format is newer than this version reads.
    """
    with open_zip(path) as archive:
        try:
            if archive.getinfo(MANIFEST_NAME).file_size > MANIFEST_MAX:
                raise ArchiveInvalid(str(path))
            with archive.open(MANIFEST_NAME) as source:
                raw = source.read(MANIFEST_MAX + 1)
        except (KeyError, zipfile.BadZipFile, OSError) as error:
            raise ArchiveInvalid(str(path)) from error
    if len(raw) > MANIFEST_MAX:
        raise ArchiveInvalid(str(path))
    return parse_manifest(raw, path)


def named_after_hash(name: str, digest: str) -> bool:
    """Tell whether an image or mask of the archive is named after the hash of its bytes (as the store is).

    Args:
        name: the name in the archive (``images/<id><ext>`` or ``images/masks/<id><ext>``).
        digest: the SHA-256 of its bytes, in hex.

    Returns:
        True for a file outside ``images/`` or one whose name starts with the first 16 digits of the hash.
    """
    if not name.startswith(IMAGES_PREFIX):
        return True
    return PurePosixPath(name).stem == digest[:ID_LENGTH]


def hash_member(archive: zipfile.ZipFile, name: str) -> tuple[str, int]:
    """Hash one file of an archive a piece at a time.

    Args:
        archive: the open archive.
        name: the file.

    Returns:
        The SHA-256 in hex and the size.
    """
    digest, size = hashlib.sha256(), 0
    with archive.open(name) as source:
        while chunk := source.read(CHUNK):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def verify(path: Path, progress: Progress, cancelled: Cancelled) -> ArchiveManifest | None:
    """Check every file of an archive against its manifest.

    Args:
        path: the ``.zip``.
        progress: called with (done, total) after each file.
        cancelled: checked between files.

    Returns:
        The manifest, or None when the check was cancelled.

    Raises:
        FileNotFound: if there is no such file.
        ArchiveInvalid: if it is not a project archive.
        ArchiveNewerFormat: if its format is newer than this version reads.
        ArchiveDamaged: if a file is missing, unlisted, or does not match the manifest.
    """
    manifest = read_manifest(path)
    with open_zip(path) as archive:
        names = [info.filename for info in archive.infolist() if not info.is_dir()]
        unlisted = sorted(set(names) - set(manifest.files) - {MANIFEST_NAME})
        if unlisted:
            raise ArchiveDamaged(unlisted[0])
        for done, entry in enumerate(manifest.files.values(), start=1):
            if cancelled():
                return None
            try:
                if archive.getinfo(entry.path).file_size != entry.size:  # refused before it is inflated
                    raise ArchiveDamaged(entry.path)
                digest, size = hash_member(archive, entry.path)
            except (KeyError, zipfile.BadZipFile, OSError, zlib.error, EOFError) as error:
                raise ArchiveDamaged(entry.path) from error
            if (digest, size) != (entry.sha256, entry.size) or not named_after_hash(entry.path, digest):
                raise ArchiveDamaged(entry.path)
            progress(done, len(manifest.files))
    return manifest
