"""A light check of the data files of a project folder, so that a damaged one is listed rather than failing.

``tasks.json`` and ``images.json`` are read by their own stores when a page of the project opens (a damaged
one with a readable previous copy is restored then, so it is not listed as damaged). The listing
of the projects only needs to know whether each one is valid JSON: the answer is kept per file until the file
changes (its modification time and size), so listing the projects again does not read them again.
"""

import json
import os
import threading
from pathlib import Path

from continuous_learning.core.storage import backup_of
from continuous_learning.projects.image_records import IMAGES_FILE
from continuous_learning.projects.task_models import TASKS_FILE

DATA_FILES: tuple[str, ...] = (TASKS_FILE, IMAGES_FILE)


def readable(path: Path) -> bool:
    """Tell whether a file holds a JSON object.

    Args:
        path: the file.

    Returns:
        True when it can be read and decoded as a JSON object.
    """
    try:
        return isinstance(json.loads(path.read_text(encoding="utf-8")), dict)
    except (OSError, UnicodeDecodeError, ValueError):
        return False


class DataFileProbe:
    """The answers of ``readable`` for the data files of the projects, kept until a file changes."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._answers: dict[Path, tuple[tuple[int, int], bool]] = {}

    def first_damaged(self, folder: Path, entries: dict[str, os.DirEntry[str]]) -> str | None:
        """Name the first data file of a project folder that is not valid JSON.

        Args:
            folder: the project folder.
            entries: its entries by name (``data_changes.folder_entries``), which give the stamps.

        Returns:
            ``tasks.json`` or ``images.json``; None when every one that exists can be read.
        """
        for name in DATA_FILES:
            path = folder / name
            try:
                info = entries[name].stat()
            except (KeyError, OSError):
                continue  # a file not written yet: the store starts empty
            stamp = (info.st_mtime_ns, info.st_size)
            with self._lock:
                known = self._answers.get(path)
            if known is not None and known[0] == stamp:
                good = known[1]
            else:
                good = readable(path) or readable(backup_of(path))  # the store restores it on its first read
                with self._lock:
                    self._answers[path] = (stamp, good)
            if not good:
                return name
        return None
