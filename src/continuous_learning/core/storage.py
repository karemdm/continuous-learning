"""JSON files on disk: atomic writes, ``format_version`` checks and migrations.

A write goes to a temporary file in the same folder, is flushed to disk and then moved over the target with
``os.replace``, so a reader sees the old file or the new one, never half of it. On Windows an antivirus or a
sync client can hold the target for a moment; the replace is retried with a growing delay. The same happens to
a reader that opens the file while another thread or program is replacing it: Windows answers with a
``PermissionError`` for that instant, so a read is retried too before the file is called damaged.
"""

import errno
import json
import os
import tempfile
import time
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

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
READ_DELAY = (
    0.01  # seconds before the first retry of a read refused with a PermissionError; doubles on each one
)

JsonObject = dict[str, Any]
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


def write_json(path: Path, data: JsonObject) -> None:
    """Write a JSON file atomically.

    Args:
        path: the target file; its folder is created when missing.
        data: the content; it must carry an integer ``format_version``.

    Raises:
        ValueError: if ``data`` has no integer ``format_version`` (a programming error).
        DiskFull: if the disk has no space left.
        WriteFailed: if the target stayed locked by another program through every retry.
        OSError: for any other failure of the disk.
    """
    if type(data.get(FORMAT_VERSION)) is not int:
        raise ValueError(f"{FORMAT_VERSION} is required to write {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    descriptor, temp_name = tempfile.mkstemp(dir=path.parent, prefix=f"{path.name}.", suffix=".tmp")
    temp = Path(temp_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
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
        OSError: if the file cannot be read (a ``PermissionError`` only after every attempt).
        ValueError: if the content is not UTF-8.
    """
    delay = READ_DELAY
    for attempt in range(READ_ATTEMPTS):
        try:
            return path.read_text(encoding="utf-8")
        except PermissionError:
            if attempt == READ_ATTEMPTS - 1:
                raise
            time.sleep(delay)
            delay *= 2
    raise AssertionError("unreachable")  # pragma: no cover (the loop returns or raises)


def read_json(
    path: Path, current_version: int, migrations: Mapping[int, Migration] | None = None
) -> JsonObject:
    """Read a JSON file and bring it to the current format version.

    The file on disk is not changed; the caller writes the migrated content back when it wants to.

    Args:
        path: the file to read.
        current_version: the ``format_version`` this code writes and understands.
        migrations: for each older version, the function that produces the next one.

    Returns:
        The content at ``current_version``.

    Raises:
        DamagedFile: if the file cannot be read, is not valid JSON, is not an object or has no valid
            ``format_version``.
        UnsupportedFormatVersion: if the file is newer than ``current_version`` or a migration is missing.
    """
    try:
        data = json.loads(read_text(path))
    except (OSError, ValueError) as error:  # UnicodeDecodeError and JSONDecodeError are ValueErrors
        raise DamagedFile(path) from error
    version = data.get(FORMAT_VERSION) if isinstance(data, dict) else None
    if type(version) is not int or version < 1:
        raise DamagedFile(path)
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
    result: JsonObject = data
    return result
