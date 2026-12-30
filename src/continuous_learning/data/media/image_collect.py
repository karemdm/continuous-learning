"""Looking for the images of a folder or an upload: names, hashes and the files that are candidates."""

import os
import re
import time
from collections.abc import Callable, Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath, PureWindowsPath

from continuous_learning.core.errors_data import FolderNotFound, FolderNotReadable
from continuous_learning.core.folder_walk import walk_folder
from continuous_learning.core.job_entry import Cancelled
from continuous_learning.core.storage import file_sha256
from continuous_learning.core.system_folders import absolute_path
from continuous_learning.projects.image_records import (
    BATCH,
    EXTENSIONS,
    ID_LENGTH,
    IGNORED_KEPT,
    NAME_MAX,
    Candidate,
    Collected,
)
from continuous_learning.projects.project_models import is_hidden

LISTING_EVERY = 0.5  # seconds between two reports of the images found while a folder is listed

# Told the number of images found so far while a folder is listed.
Listed = Callable[[int], None]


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
    return file_sha256(path)[:ID_LENGTH]


def clean_upload_name(name: str) -> str:
    r"""Reduce the name sent by a browser to a plain file name.

    Args:
        name: the name as sent (it may carry a folder, with ``/`` or ``\\``).

    Returns:
        The last part of the name without control, text-direction or other invisible characters, limited to
        255 characters; ``image`` when nothing is left.
    """
    visible = "".join(char for char in name if not is_hidden(char))
    last = PureWindowsPath(PurePosixPath(visible).name).name.strip()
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


def collect(
    paths: Iterable[Path], cancelled: Cancelled | None = None, listed: Listed | None = None
) -> Collected:
    """Expand files and folders into the files to import.

    A folder is walked recursively in a stable order; hidden folders and macOS ``._`` files are skipped, a
    file of another type is only counted, a subfolder that cannot be listed is named in ``unreadable`` and a
    data folder of the app found inside is left out and named in ``data_folders``. A
    path given directly is always kept (it is refused with a reason if it is not a supported image). A big
    folder takes a while to list: the stop request is checked at each folder and the number of images found
    is told every ``LISTING_EVERY`` seconds.

    Args:
        paths: files and/or folders.
        cancelled: tells whether to stop listing (checked before each folder), or None.
        listed: told the number of images found so far, or None.

    Returns:
        The candidates, the number of files left out and the names of the first of them, the subfolders that
        could not be listed and the data folders left out; ``cancelled`` when the listing stopped early.
    """
    candidates: list[Candidate] = []
    ignored_names: list[str] = []
    unreadable: list[str] = []
    data_folders: list[str] = []
    ignored = 0
    told = time.monotonic()
    for path in paths:
        if not path.is_dir():
            candidates.append(Candidate(path, path.name, str(path.parent)))
            continue
        refused: list[str] = []
        skipped: list[str] = []
        for folder, subfolders, files in walk_folder(path, refused, skipped):
            if cancelled is not None and cancelled():
                return Collected(candidates, ignored, tuple(ignored_names), True, tuple(unreadable))
            subfolders[:] = sorted(name for name in subfolders if not name.startswith("."))
            ignored += take_files(folder, files, candidates, ignored_names)
            if listed is not None and time.monotonic() - told >= LISTING_EVERY:
                listed(len(candidates))
                told = time.monotonic()
        unreadable.extend(inside_paths(refused, path))
        data_folders.extend(inside_paths(skipped, path))
    return Collected(candidates, ignored, tuple(ignored_names), False, tuple(unreadable), tuple(data_folders))


def inside_paths(folders: Iterable[str], root: Path) -> list[str]:
    """Name folders found while walking ``root`` by their path inside it.

    Args:
        folders: the folders, as the walk gave them.
        root: the folder walked.

    Returns:
        Each path inside ``root``, with ``/``.
    """
    return [Path(os.path.relpath(folder, root)).as_posix() for folder in folders]


def take_files(
    folder: str, files: Iterable[str], candidates: list[Candidate], ignored_names: list[str]
) -> int:
    """Sort the files of one folder into images to import and files left alone.

    Args:
        folder: the folder.
        files: the names of its files.
        candidates: the images so far (the images of the folder are added, in name order).
        ignored_names: the names of the first files left alone (filled up to ``IGNORED_KEPT``).

    Returns:
        How many files of the folder are left alone (macOS ``._`` files are not counted).
    """
    ignored = 0
    for name in sorted(files):
        if name.startswith("._"):
            continue
        if Path(name).suffix.lower() in EXTENSIONS:
            candidates.append(Candidate(Path(folder) / name, name, folder))
        else:
            ignored += 1
            if len(ignored_names) < IGNORED_KEPT:
                ignored_names.append(name)
    return ignored


def common_folder(candidates: Sequence[Candidate]) -> str:
    """Find the folder that holds every file read from disk (an upload names its files itself).

    Args:
        candidates: the files of an import.

    Returns:
        The deepest folder that holds them all; empty when there is none (no such file, or several drives).
    """
    folders = [str(item.path.parent) for item in candidates if not item.source]
    try:
        return os.path.commonpath(folders) if folders else ""
    except ValueError:  # files of several drives share no folder
        return ""


def inner_path(candidate: Candidate, root: str) -> str:
    """Name a file by where it was inside the import, so files of one name in two folders differ.

    Args:
        candidate: the file.
        root: the folder that holds every file of the import (see ``common_folder``).

    Returns:
        The path of an upload as the browser gave it, the path inside ``root`` with ``/``, or the file name
        when the file is not inside ``root``.
    """
    if candidate.source:
        return candidate.source
    try:
        return candidate.path.relative_to(root).as_posix() if root else candidate.name
    except ValueError:  # not inside the root
        return candidate.name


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
