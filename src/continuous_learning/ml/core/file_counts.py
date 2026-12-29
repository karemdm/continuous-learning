"""Count the files of a cache folder without listing the folders that did not change.

Listing a folder of thousands of thumbnails on each request takes a third of a second. A folder gets a new
modification time when a file is added to it or removed from it, so each folder keeps the count of its own
files with that time and the names of its subfolders: a request only reads the time of every folder and lists
the folders that changed. A count stays exact after an import, a delete or a clear, and a folder changed in
the last moments is listed again at the next request, so two changes within one clock tick are never lost.
"""

import os
import time
from dataclasses import dataclass
from pathlib import Path

SETTLE_NS = 2_000_000_000  # a folder changed more recently than this is listed again next time


@dataclass(frozen=True)
class Listing:
    """What one listing of a folder found.

    Attributes:
        mtime_ns: the modification time of the folder when it was listed.
        files: how many entries are not plain folders (a link counts as one file, never followed).
        folders: the plain subfolders.
    """

    mtime_ns: int
    files: int
    folders: tuple[str, ...]


KNOWN: dict[str, Listing] = {}


def list_folder(folder: str, mtime_ns: int) -> Listing:
    """List one folder.

    Args:
        folder: the folder.
        mtime_ns: its modification time, read before the listing.

    Returns:
        The count of its files and its subfolders.
    """
    files = 0
    folders: list[str] = []
    with os.scandir(folder) as entries:
        for entry in entries:
            if entry.is_dir(follow_symlinks=False) and not entry.is_junction():
                folders.append(entry.path)
            else:
                files += 1
    return Listing(mtime_ns, files, tuple(folders))


def count_files(folder: Path) -> int:
    """Count the files inside a folder, subfolders included.

    Args:
        folder: the folder.

    Returns:
        The number of files; a folder that cannot be read counts 0.
    """
    total = 0
    pending = [str(folder)]
    now = time.time_ns()
    while pending:
        path = pending.pop()
        try:
            mtime_ns = os.stat(path).st_mtime_ns
            known = KNOWN.get(path)
            if known is None or known.mtime_ns != mtime_ns:
                gone = set(known.folders) if known else set()
                known = list_folder(path, mtime_ns)
                for name in gone - set(known.folders):
                    KNOWN.pop(name, None)
                if now - mtime_ns > SETTLE_NS:
                    KNOWN[path] = known
                else:
                    KNOWN.pop(path, None)
        except OSError:
            KNOWN.pop(path, None)
            continue
        total += known.files
        pending.extend(known.folders)
    return total
