"""When the data of a project last changed: the newest write among its files.

``Project.updated`` moves when the project itself is edited (name, classes, types). Importing images,
labeling, tagging or removing images write other files of the project folder and not ``project.json``, so
the Projects list reads this time as well and shows the later of the two as "Updated". The caches that the
app rebuilds by itself (the label index) and the leftovers of a write (``.tmp``, ``.bak``) do not count.
"""

import os
from datetime import UTC, datetime
from pathlib import Path

LABELS_FOLDER = "labels"  # one file per image: a new or replaced label changes the time of the folder
IGNORED_SUFFIXES = (".tmp", ".bak")
IGNORED_NAMES = ("labels.index.json",)


def _counts(name: str, is_file: bool) -> bool:
    """Tell whether a name of the project folder says something changed.

    Args:
        name: the name of the entry.
        is_file: whether it is a file (otherwise a folder).

    Returns:
        True for a data file (``images.json``, ``tags.json``...) and for the labels folder.
    """
    if is_file:
        return name.endswith(".json") and name not in IGNORED_NAMES and not name.endswith(IGNORED_SUFFIXES)
    return name == LABELS_FOLDER


def last_data_change(folder: Path) -> str | None:
    """Give the time of the newest write among the data files of a project folder.

    Args:
        folder: the folder of the project.

    Returns:
        The time in ISO 8601 UTC, to the second (as ``utc_now`` writes it), or None when nothing can be read.
    """
    newest = 0.0
    try:
        with os.scandir(folder) as entries:
            for entry in entries:
                if _counts(entry.name, entry.is_file()):
                    newest = max(newest, entry.stat().st_mtime)
    except OSError:
        return None
    return datetime.fromtimestamp(newest, UTC).isoformat(timespec="seconds") if newest else None
