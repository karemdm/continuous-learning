"""Tell whether a cached weights file is still the pinned one, hashing it only when it changed on disk.

The size alone does not prove a file is intact: a flipped byte keeps it. A file is hashed when it is
downloaded and again before a job reads it, and its SHA-256 is compared with the catalogue. To avoid hashing a
large file at every job, each file that matched is recorded with its size and modification time in
``<workspace>/cache/weights-verified.json``; while both stay the same the record stands. Any write to the file
changes its modification time, so it is hashed again. ``verify`` ignores the records and hashes every file.

The record is a hint: losing it (a cleared cache, two jobs writing at once) only means one more hash.
"""

import hashlib
import json
import os
from pathlib import Path

from continuous_learning.core.storage import JsonObject, replace_file

VERIFIED_FILE = Path("cache") / "weights-verified.json"
HASH_CHUNK = 4 * 1024 * 1024


def file_sha256(path: Path) -> str:
    """Hash a file.

    Args:
        path: the file.

    Returns:
        Its SHA-256 in hex.

    Raises:
        OSError: if it cannot be read.
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(HASH_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def read_records(workspace_root: Path) -> JsonObject:
    """Read the records of the files that matched.

    Args:
        workspace_root: the workspace.

    Returns:
        File name to ``[sha256, size, mtime_ns]``; empty when there is none or it cannot be read.
    """
    try:
        data = json.loads((workspace_root / VERIFIED_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def write_records(workspace_root: Path, records: JsonObject) -> None:
    """Write the records (a failure leaves the old ones: they are a hint only).

    Args:
        workspace_root: the workspace.
        records: file name to ``[sha256, size, mtime_ns]``.
    """
    target = workspace_root / VERIFIED_FILE
    part = target.with_name(target.name + f".{os.getpid()}.tmp")
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        part.write_text(json.dumps(records, sort_keys=True), encoding="utf-8")
        replace_file(part, target)
    except OSError:
        part.unlink(missing_ok=True)


def stamp(path: Path, sha256: str) -> list[object]:
    """Give the record of a file that matched.

    Args:
        path: the file.
        sha256: its pinned SHA-256.

    Returns:
        ``[sha256, size, mtime_ns]``.
    """
    status = path.stat()
    return [sha256, status.st_size, status.st_mtime_ns]


def record(workspace_root: Path, path: Path, sha256: str) -> None:
    """Record that a file matched its pinned SHA-256 as it is now.

    Args:
        workspace_root: the workspace.
        path: the file.
        sha256: its pinned SHA-256.
    """
    records = read_records(workspace_root)
    try:
        records[path.name] = stamp(path, sha256)
    except OSError:
        return
    write_records(workspace_root, records)


def is_intact(workspace_root: Path, path: Path, sha256: str, force: bool = False) -> bool:
    """Tell whether a cached file is the pinned one.

    Args:
        workspace_root: the workspace.
        path: the cached file.
        sha256: its pinned SHA-256.
        force: hash it even when its record still stands.

    Returns:
        True when its record stands (and ``force`` is off) or its SHA-256 matches; False when it does not
        match or cannot be read.
    """
    try:
        current = stamp(path, sha256)
        if not force and read_records(workspace_root).get(path.name) == current:
            return True
        matches = file_sha256(path) == sha256
    except OSError:
        return False
    if matches:
        record(workspace_root, path, sha256)
    return matches
