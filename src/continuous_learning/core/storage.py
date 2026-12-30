"""JSON files on disk: atomic writes, ``format_version`` checks and migrations.

A write goes to a temporary file in the same folder, is flushed to disk and then moved over the target with
``os.replace``, so a reader sees the old file or the new one, never half of it. On Windows an antivirus or a
sync client can hold the target for a moment; the replace is retried with a growing delay. The same happens to
a reader that opens the file while another thread or program is replacing it: Windows answers with a
``PermissionError``, or a ``FileNotFoundError``, for that instant, so a read is retried too before the file is
called damaged. A missing file is retried only while it is back or a temporary copy of a writer sits next to
it, so a file that was never written still fails at once.

The data files of a project and the job queue are written with ``backup=True``: the copy being replaced is
kept as ``<name>.bak``, and a read that finds the file damaged takes the content of that copy, puts it back in
place and keeps the damaged file aside as ``<name>.damaged``.
"""

import errno
import glob
import hashlib
import json
import logging
import os
import shutil
import tempfile
import time
import uuid
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, BinaryIO

from continuous_learning.core.errors_projects import (
    DamagedFile,
    DiskFull,
    UnsupportedFormatVersion,
    WriteFailed,
)

FORMAT_VERSION = "format_version"
REPLACE_ATTEMPTS = 6
REPLACE_DELAY = 0.05  # seconds before the first retry; doubles on each one
READ_ATTEMPTS = 8
READ_DELAY = 0.01  # seconds before the first retry of a refused read; doubles on each one
WINDOWS = os.name == "nt"  # only there does an open during a replace fail
BACKUP_SUFFIX = ".bak"
HASH_CHUNK = 1 << 20  # bytes hashed at a time, so a big file is never loaded whole
DAMAGED_SUFFIX = ".damaged"

LOGGER = logging.getLogger(__name__)

JsonObject = dict[str, Any]
# (mtime_ns, size) of a file: if both are the same, the file is taken as unchanged
Stamp = tuple[int, int]
# Turns the content of version N into the content of version N + 1.
Migration = Callable[[JsonObject], JsonObject]


def identity_migration(data: JsonObject) -> JsonObject:
    """Bring a file to the next format version when the new version only adds optional keys.

    Args:
        data: the content of the older version.

    Returns:
        The same content.
    """
    return data


def utc_now() -> str:
    """Give the current time for the files.

    Returns:
        UTC time in ISO 8601, to the second.
    """
    return datetime.now(UTC).isoformat(timespec="seconds")


def backup_of(path: Path) -> Path:
    """Name the previous copy of a data file.

    Args:
        path: the data file.

    Returns:
        ``<name>.bak`` next to it.
    """
    return path.with_name(path.name + BACKUP_SUFFIX)


def copy_aside(source: Path, target: Path) -> None:
    """Put a copy of a file at ``target`` atomically: a hard link when the disk allows one, else a copy.

    Args:
        source: the file to copy.
        target: where the copy goes; an older file there is replaced.

    Raises:
        OSError: if the disk refuses both the link and the copy.
    """
    temp = target.with_name(f"{target.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        try:
            os.link(source, temp)
        except OSError:
            shutil.copyfile(source, temp)
        replace_file(temp, target)
    finally:
        if temp.exists():
            temp.unlink()


def write_bytes(path: Path, content: bytes | Callable[[BinaryIO], object]) -> None:
    """Write a file atomically: to a temporary file in the same folder, flushed to disk, then moved over it.

    Args:
        path: the target file; its folder is created when missing.
        content: the bytes, or a function that puts them in the open temporary file.

    Raises:
        DiskFull: if the disk has no space left.
        WriteFailed: if the target stayed locked by another program through every retry.
        OSError: for any other failure of the disk.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temp_name = tempfile.mkstemp(dir=path.parent, prefix=f"{path.name}.", suffix=".tmp")
    temp = Path(temp_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            if isinstance(content, bytes):
                handle.write(content)
            else:
                content(handle)
            handle.flush()
            os.fsync(handle.fileno())
        replace_file(temp, path)
    except OSError as error:
        temp.unlink(missing_ok=True)
        if error.errno == errno.ENOSPC:
            raise DiskFull(path) from error
        raise
    except BaseException:
        temp.unlink(missing_ok=True)
        raise


def file_sha256(path: Path) -> str:
    """Hash a file in chunks.

    Args:
        path: the file.

    Returns:
        The SHA-256 of its bytes, in hexadecimal.

    Raises:
        OSError: if it cannot be read.
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(HASH_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, data: JsonObject, *, backup: bool = False, compact: bool = False) -> None:
    """Write a JSON file atomically.

    The big stores the app rewrites at every change (the image index, the tasks, the labels) are written
    compact: indenting makes the encoder several times slower and the file a fifth larger. The small files a
    person may open stay indented. Reading takes both, since both are JSON.

    Args:
        path: the target file; its folder is created when missing.
        data: the content; it must carry an integer ``format_version``.
        backup: keep the copy being replaced as ``<name>.bak`` (copied as it is, not encoded again).
        compact: write it without indentation or spaces.

    Raises:
        ValueError: if ``data`` has no integer ``format_version`` (a programming error).
        DiskFull: if the disk has no space left.
        WriteFailed: if the target stayed locked by another program through every retry.
        OSError: for any other failure of the disk.
    """
    if type(data.get(FORMAT_VERSION)) is not int:
        raise ValueError(f"{FORMAT_VERSION} is required to write {path}")
    if compact:
        text = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    else:
        text = json.dumps(data, ensure_ascii=False, indent=2)
    content = (text + "\n").encode("utf-8")
    if backup and path.is_file():
        copy_aside(path, backup_of(path))
    write_bytes(path, content)


def replace_file(source: Path, target: Path) -> None:
    """Move ``source`` over ``target``, retrying while Windows reports the target as in use.

    Args:
        source: the finished temporary file.
        target: the file to replace.

    Raises:
        WriteFailed: if every attempt hit a ``PermissionError``.
    """
    delay = REPLACE_DELAY
    for attempt in range(REPLACE_ATTEMPTS):
        try:
            os.replace(source, target)
            return
        except PermissionError as error:
            if attempt == REPLACE_ATTEMPTS - 1:
                raise WriteFailed(target) from error
            time.sleep(delay)
            delay *= 2


def read_text(path: Path) -> str:
    """Read a text file, retrying while it is being replaced (Windows refuses the open for that instant).

    Args:
        path: the file to read.

    Returns:
        The content, decoded as UTF-8.

    Raises:
        OSError: if the file cannot be read (a ``PermissionError``, or on Windows a ``FileNotFoundError`` of a
            file being replaced, only after every attempt).
        ValueError: if the content is not UTF-8.
    """
    delay = READ_DELAY
    for attempt in range(READ_ATTEMPTS):
        try:
            return path.read_text(encoding="utf-8")
        except FileNotFoundError:
            if not WINDOWS or attempt == READ_ATTEMPTS - 1 or (attempt > 0 and not being_replaced(path)):
                raise
        except PermissionError:
            if attempt == READ_ATTEMPTS - 1:
                raise
        time.sleep(delay)
        delay *= 2
    raise AssertionError("unreachable")  # pragma: no cover (the loop returns or raises)


def being_replaced(path: Path) -> bool:
    """Tell whether a missing file may only be in the middle of a replace.

    Args:
        path: the file a read did not find.

    Returns:
        True when it is there again or a temporary copy of a writer of this module sits next to it.
    """
    return path.exists() or any(path.parent.glob(f"{glob.escape(path.name)}.*.tmp"))


def read_json(
    path: Path,
    current_version: int,
    migrations: Mapping[int, Migration] | None = None,
    *,
    backup: bool = False,
) -> JsonObject:
    """Read a JSON file and bring it to the current format version.

    The file on disk is not changed by a migration; the caller writes the migrated content back when it wants
    to. With ``backup``, a damaged file that has a readable ``<name>.bak`` is restored from it first.

    Args:
        path: the file to read.
        current_version: the ``format_version`` this code writes and understands.
        migrations: for each older version, the function that produces the next one.
        backup: restore a damaged file from its previous copy.

    Returns:
        The content at ``current_version``.

    Raises:
        DamagedFile: if the file cannot be read, is not valid JSON, is not an object or has no valid
            ``format_version``.
        UnsupportedFormatVersion: if the file is newer than ``current_version`` or a migration is missing.
    """
    try:
        data = load_versioned(path)
    except DamagedFile:
        if not backup or not path.exists() or not restore_backup(path):
            raise
        data = load_versioned(path)
    version = data[FORMAT_VERSION]
    if version > current_version:
        raise UnsupportedFormatVersion(path, version, current_version)
    registry = migrations or {}
    while version < current_version:
        migrate = registry.get(version)
        if migrate is None:
            raise UnsupportedFormatVersion(path, version, current_version)
        data = migrate(data)
        version += 1
        data[FORMAT_VERSION] = version
    return data


def read_types(path: Path, format_version: int) -> JsonObject:
    """Read the ``types`` object of a file that keeps one setting per annotation type.

    Args:
        path: the file.
        format_version: the format version the file is written in.

    Returns:
        The ``types`` object, empty when the file does not exist.

    Raises:
        DamagedFile: if the file cannot be read or ``types`` is not an object.
    """
    if not path.is_file():
        return {}
    types = read_json(path, format_version).get("types", {})
    if not isinstance(types, dict):
        raise DamagedFile(path)
    return types


def write_type(path: Path, format_version: int, annotation_type: str, value: Any) -> None:
    """Write the setting of one annotation type in a file that keeps one per type (the others stay).

    Call it under the lock of the project.

    Args:
        path: the file.
        format_version: the format version the file is written in.
        annotation_type: the annotation type.
        value: its setting.

    Raises:
        DamagedFile: if the file cannot be read or ``types`` is not an object.
    """
    types = dict(read_types(path, format_version))
    types[annotation_type] = value
    write_json(path, {"format_version": format_version, "types": types})


def load_versioned(path: Path) -> JsonObject:
    """Read a JSON object that carries a valid ``format_version``.

    Args:
        path: the file to read.

    Returns:
        The content as written.

    Raises:
        DamagedFile: if the file cannot be read, is not valid JSON, is not an object or has no valid
            ``format_version``.
    """
    try:
        data = json.loads(read_text(path))
    except (OSError, ValueError) as error:  # UnicodeDecodeError and JSONDecodeError are ValueErrors
        raise DamagedFile(path) from error
    version = data.get(FORMAT_VERSION) if isinstance(data, dict) else None
    if type(version) is not int or version < 1:
        raise DamagedFile(path)
    result: JsonObject = data
    return result


def restore_backup(path: Path) -> bool:
    """Put the previous copy of a damaged file back in place; the damaged file is kept as ``<name>.damaged``.

    Args:
        path: the damaged file.

    Returns:
        True when a readable ``<name>.bak`` was put back.
    """
    backup = backup_of(path)
    if not backup.is_file():
        return False
    try:
        load_versioned(backup)
    except DamagedFile:
        return False
    try:
        copy_aside(path, path.with_name(path.name + DAMAGED_SUFFIX))
        copy_aside(backup, path)
    except (OSError, WriteFailed) as error:
        LOGGER.warning("could not restore %s from its previous copy: %s", path, error)
        return False
    LOGGER.warning("%s was damaged; restored from %s", path, backup.name)
    return True
