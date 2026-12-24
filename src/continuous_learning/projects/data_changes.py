"""When the data of a project last changed: the newest write among its files.

``Project.updated`` moves when the project itself is edited (name, classes, types). Importing images,
labeling, tagging or removing images write other files of the project folder and not ``project.json``, so
the Projects list reads this time as well and shows the later of the two as "Updated". The caches that the
app rebuilds by itself (the label indexes) and the leftovers of a write (``.tmp``, ``.bak``) do not count, nor
``project.json``: its own ``updated`` already says when it was edited.
"""

import os
from datetime import UTC, datetime
from pathlib import Path

from continuous_learning.projects.project_models import CLASSIFICATION, PROJECT_FILE

LABELS_FOLDER = "labels"  # one file per image: a new or replaced label changes the time of the folder
IGNORED_SUFFIXES = (".tmp", ".bak")
INDEX_PREFIX = "labels."
INDEX_SUFFIX = ".index.json"


def index_name(annotation_type: str) -> str:
    """Give the name of the file where the label index of an annotation type is saved.

    Args:
        annotation_type: the annotation type id.

    Returns:
        ``labels.index.json`` for ``classification`` (the name the released versions use), else
        ``labels.<type>.index.json``.
    """
    return (
        "labels.index.json" if annotation_type == CLASSIFICATION else f"labels.{annotation_type}.index.json"
    )


def is_index(name: str) -> bool:
    """Tell whether a file name is a saved label index, which the app rebuilds by itself.

    Args:
        name: the file name.

    Returns:
        True for ``labels.index.json`` and every ``labels.<type>.index.json``.
    """
    return name.startswith(INDEX_PREFIX) and name.endswith(INDEX_SUFFIX)


def _counts(name: str, is_file: bool) -> bool:
    """Tell whether a name of the project folder says something changed.

    Args:
        name: the name of the entry.
        is_file: whether it is a file (otherwise a folder).

    Returns:
        True for a data file (``images.json``, ``tags.json``...) and for the labels folder; False for
        ``project.json``.
    """
    if is_file:
        return (
            name.endswith(".json")
            and name != PROJECT_FILE
            and not is_index(name)
            and not name.endswith(IGNORED_SUFFIXES)
        )
    return name == LABELS_FOLDER


def folder_entries(folder: Path) -> dict[str, os.DirEntry[str]]:
    """Read a folder once, by name; on Windows the entries already carry their time and size, so no ``stat``.

    Args:
        folder: the folder.

    Returns:
        Its entries by name; empty when it cannot be read.
    """
    try:
        with os.scandir(folder) as entries:
            return {entry.name: entry for entry in entries}
    except OSError:
        return {}


def last_data_change(entries: dict[str, os.DirEntry[str]]) -> str | None:
    """Give the time of the newest write among the data files of a project folder.

    Args:
        entries: the entries of the project folder (``folder_entries``).

    Returns:
        The time in ISO 8601 UTC, to the second (as ``utc_now`` writes it), or None when nothing can be read.
    """
    newest = 0.0
    try:
        for entry in entries.values():
            if _counts(entry.name, entry.is_file()):
                newest = max(newest, entry.stat().st_mtime)
    except OSError:
        return None
    return datetime.fromtimestamp(newest, UTC).isoformat(timespec="seconds") if newest else None
