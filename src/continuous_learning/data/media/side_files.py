"""Keep a small per-project file (tags, notes, marks, exclusions, views, ignores) that cannot be read.

These files hold what people wrote by hand. A store reads a damaged file, or one written by a newer version,
as empty so the pages still open; it must then never replace that file, or everything in it is lost.
"""

from pathlib import Path

from continuous_learning.core.storage import read_json


def refuse_unreadable(path: Path, current_version: int) -> None:
    """Refuse to replace or remove a file that exists but cannot be read.

    Args:
        path: the file about to be written or removed.
        current_version: the ``format_version`` the store writes and understands.

    Raises:
        DamagedFile: if the file exists but is not a valid JSON object with a ``format_version``.
        UnsupportedFormatVersion: if the file was written by a newer version.
    """
    if path.is_file():
        read_json(path, current_version)
