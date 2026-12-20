"""Looking for the images of a folder or an upload: names, hashes and the files that are candidates."""

import hashlib
import os
import re
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath, PureWindowsPath

from continuous_learning.core.errors_data import FolderNotFound, FolderNotReadable
from continuous_learning.core.system_folders import absolute_path
from continuous_learning.projects.image_records import (
    BATCH,
    CHUNK,
    EXTENSIONS,
    ID_LENGTH,
    IGNORED_KEPT,
    NAME_MAX,
    Candidate,
    Collected,
)


def now_group() -> str:
    """Name the group of a browser upload, which has no folder.

    Returns:
        ``upload-`` and the UTC time to the second.
    """
    return "upload-" + datetime.now(UTC).strftime("%Y%m%dT%H%M%S")


def batch_size(known: int) -> int:
    """Tell how many changes may wait before the index is written again.

    A big index is large to rewrite, so it is written less often.

    Args:
        known: the number of images in the index.

    Returns:
        ``BATCH``, or 5% of the index when that is more.
    """
    return max(BATCH, known // 20)


def hash_file(path: Path) -> str:
    """Compute the image id of a file, reading it in chunks.

    Args:
        path: the file.

    Returns:
        The first 16 hex digits of the SHA-256 of its bytes.

    Raises:
        OSError: if the file cannot be read.
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()[:ID_LENGTH]


def clean_upload_name(name: str) -> str:
    r"""Reduce the name sent by a browser to a plain file name.

    Args:
        name: the name as sent (it may carry a folder, with ``/`` or ``\\``).

    Returns:
        The last part of the name, limited to 255 characters; ``image`` when nothing is left.
    """
    last = PureWindowsPath(PurePosixPath(name).name).name.strip()
    return last[-NAME_MAX:] if last else "image"


def upload_folder(path: str) -> str:
    r"""Reduce the relative path sent by a browser to the folder of the file, safe to compare.

    Args:
        path: the relative path as sent (``set/masks/a.png``, with ``/`` or ``\``); empty when none was sent.

    Returns:
        The folder with ``/``, without empty, ``.`` and ``..`` parts; empty for a loose file.
    """
    parts = [part for part in re.split(r"[\\/]+", path)[:-1] if part not in ("", ".", "..")]
    return "/".join(parts)


def collect(paths: Iterable[Path]) -> Collected:
    """Expand files and folders into the files to import.

    A folder is walked recursively in a stable order; hidden folders and macOS ``._`` files are skipped and a
    file of another type is only counted. A path given directly is always kept (it is refused with a reason if
    it is not a supported image).

    Args:
        paths: files and/or folders.

    Returns:
        The candidates, the number of files left out and the names of the first of them.
    """
    candidates: list[Candidate] = []
    ignored = 0
    ignored_names: list[str] = []
    for path in paths:
        if not path.is_dir():
            candidates.append(Candidate(path, path.name, str(path.parent)))
            continue
        for folder, subfolders, files in os.walk(path):
            subfolders[:] = sorted(name for name in subfolders if not name.startswith("."))
            for name in sorted(files):
                if name.startswith("._"):
                    continue
                if Path(name).suffix.lower() in EXTENSIONS:
                    candidates.append(Candidate(Path(folder) / name, name, folder))
                else:
                    ignored += 1
                    if len(ignored_names) < IGNORED_KEPT:
                        ignored_names.append(name)
    return Collected(candidates, ignored, tuple(ignored_names))


def check_folder(path: str) -> Path:
    """Validate the folder given for an import.

    Args:
        path: the folder as typed (``~`` is expanded), a full path.

    Returns:
        The absolute folder.

    Raises:
        FolderNotAbsolute: if it is not a full path.
        FolderNotFound: if it does not exist or is not a folder.
        FolderNotReadable: if it cannot be listed.
    """
    folder = absolute_path(path)
    if not folder.is_dir():
        raise FolderNotFound(path)
    try:
        with os.scandir(folder):
            pass
    except OSError as error:
        raise FolderNotReadable(path) from error
    return folder.resolve()
