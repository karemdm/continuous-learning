"""A walk through a folder that does not enter a link to another folder."""

import os
from collections.abc import Iterator


def walk_folder(root: str | os.PathLike[str]) -> Iterator[tuple[str, list[str], list[str]]]:
    """Walk a folder like ``os.walk``, leaving out the subfolders that are a symbolic link or a junction.

    A junction (Windows) that points back to a folder above it would otherwise be entered again and again,
    until the path is too long. Like with ``os.walk``, the caller may still prune ``subfolders`` in place.

    Args:
        root: the folder.

    Yields:
        ``(folder, subfolders, files)`` of each folder, as ``os.walk`` does.
    """
    for folder, subfolders, files in os.walk(root):
        subfolders[:] = [
            name
            for name in subfolders
            if not (os.path.islink(path := os.path.join(folder, name)) or os.path.isjunction(path))
        ]
        yield folder, subfolders, files
