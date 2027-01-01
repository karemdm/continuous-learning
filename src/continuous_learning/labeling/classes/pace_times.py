"""The times a person last labeled the recently changed label files, saved so a start reads none again.

The pace of labeling reads ``updated.at`` from the label files changed in the last days. After a large import
those are every file of the project, and the labels kept in memory are gone after a restart, so the first pace
of each start would read them all. Each time found (or the absence of one: an import is no pace of labeling)
is saved with the ``(mtime_ns, size)`` stamp of its file in ``labels.<type>.pace.index.json``, next to the
label index. Like the index it is a cache, left out of an archive and always disposable: a row whose stamp
differs from the file's is read again, and a lost or damaged file only makes the next pace slower.
"""

import json
import logging
import threading
from pathlib import Path

from continuous_learning.core.errors import AppError
from continuous_learning.core.storage import JsonObject, Stamp, write_json
from continuous_learning.projects.data_changes import INDEX_PREFIX, INDEX_SUFFIX

LOGGER = logging.getLogger(__name__)

TIMES_VERSION = 1  # the format of the saved rows

PaceRows = dict[str, tuple[Stamp, str]]  # by image id: the stamp of the file and the time ("" for none)


def pace_name(annotation_type: str) -> str:
    """Give the name of the file where the recent label times of an annotation type are saved.

    Args:
        annotation_type: the annotation type id.

    Returns:
        ``labels.<type>.pace.index.json``: a name of a label index, so an archive leaves it out.
    """
    return f"{INDEX_PREFIX}{annotation_type}.pace{INDEX_SUFFIX}"


def load_rows(path: Path) -> PaceRows:
    """Read the saved times; anything wrong with the file means "nothing saved".

    Args:
        path: the file.

    Returns:
        The rows by image id.
    """
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("format_version") != TIMES_VERSION:
            return {}
        rows = data["rows"]
        return {str(key): ((int(row[0]), int(row[1])), str(row[2])) for key, row in rows.items()}
    except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError):
        return {}


def save_rows(path: Path, rows: PaceRows) -> None:
    """Save the times; a failure is logged and ignored (the labels are safe, the file is a cache).

    Args:
        path: the file.
        rows: the rows by image id.
    """
    data: JsonObject = {
        "format_version": TIMES_VERSION,
        "rows": {key: [stamp[0], stamp[1], at] for key, (stamp, at) in rows.items()},
    }
    try:
        write_json(path, data, compact=True)
    except (AppError, OSError) as error:
        LOGGER.warning("could not save the label times %s: %s", path, error)


class PaceTimes:
    """The saved label times of the annotation types of the projects of a workspace, read once."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._rows: dict[Path, PaceRows] = {}

    def rows(self, path: Path) -> PaceRows:
        """Give the rows saved in a file, read once per process.

        Args:
            path: the file.

        Returns:
            The rows by image id; do not change them.
        """
        with self._lock:
            kept = self._rows.get(path)
        if kept is None:
            kept = load_rows(path)
            with self._lock:
                kept = self._rows.setdefault(path, kept)
        return kept

    def keep(self, path: Path, rows: PaceRows) -> None:
        """Keep and save the rows of a file when they changed.

        Args:
            path: the file.
            rows: the rows by image id.
        """
        with self._lock:
            if self._rows.get(path) == rows:
                return
            self._rows[path] = rows
        save_rows(path, rows)
