"""A walk through a folder that does not enter a link to another folder."""

import os
from collections.abc import Iterator


def walk_folder(
    root: str | os.PathLike[str], unreadable: list[str] | None = None
) -> Iterator[tuple[str, list[str], list[str]]]:
    """Walk a folder like ``os.walk``, leaving out the subfolders that are a symbolic link or a junction.

    A junction (Windows) that points back to a folder above it would otherwise be entered again and again,
    until the path is too long. Like with ``os.walk``, the caller may still prune ``subfolders`` in place.
    The kind of each entry comes from the listing itself, so a folder with thousands of subfolders is told
    without one more look at each of them.

    Args:
        root: the folder.
        unreadable: filled with the folders that could not be listed (no permission, a path longer than the
            system takes...), which are left out; None to leave them out without a word, as ``os.walk`` does.

    Yields:
        ``(folder, subfolders, files)`` of each folder, top first, as ``os.walk`` does.
    """
    pending = [os.fspath(root)]
    while pending:
        folder = pending.pop()
        try:
            with os.scandir(folder) as listing:
                entries = list(listing)
        except OSError:
            if unreadable is not None:
                unreadable.append(folder)
            continue
        subfolders: list[str] = []
        files: list[str] = []
        for entry in entries:
            if not is_folder(entry):
                files.append(entry.name)
            elif not (entry.is_symlink() or entry.is_junction()):
                subfolders.append(entry.name)
        yield folder, subfolders, files
        pending.extend(os.path.join(folder, name) for name in reversed(subfolders))


def is_folder(entry: os.DirEntry[str]) -> bool:
    """Tell whether an entry is a folder, following a link like ``os.walk`` does.

    Args:
        entry: an entry of a listing.

    Returns:
        True for a folder or a link to one; False for anything else or an entry that cannot be read.
    """
    try:
        return entry.is_dir()
    except OSError:
        return False
