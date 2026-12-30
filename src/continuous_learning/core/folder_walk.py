"""A walk through a folder that does not enter a link to another folder, nor the data folder of the app."""

import os
from collections.abc import Iterator

from continuous_learning.core.workspace import WORKSPACE_FILE

# What tells a data folder of the app: its ``workspace.json`` beside the folder of its projects
DATA_FOLDER_FILE = WORKSPACE_FILE
DATA_FOLDER_SUBFOLDER = "projects"


def walk_folder(
    root: str | os.PathLike[str],
    unreadable: list[str] | None = None,
    data_folders: list[str] | None = None,
) -> Iterator[tuple[str, list[str], list[str]]]:
    """Walk a folder like ``os.walk``, leaving out links, junctions and the data folders of the app.

    A junction (Windows) that points back to a folder above it would otherwise be entered again and again,
    until the path is too long. A data folder of the app found inside (``is_data_folder``) holds copies of
    images and their thumbnails, which are never the person's images, so it is left out with all it holds.
    Like with ``os.walk``, the caller may still prune ``subfolders`` in place. The kind of each entry comes
    from the listing itself, so a folder with thousands of subfolders is told without one more look at each.

    Args:
        root: the folder (walked even when it is a data folder: the caller checks that).
        unreadable: filled with the folders that could not be listed (no permission, a path longer than the
            system takes...), which are left out; None to leave them out without a word, as ``os.walk`` does.
        data_folders: filled with the data folders of the app that were left out; None to leave them out
            without a word.

    Yields:
        ``(folder, subfolders, files)`` of each folder, top first, as ``os.walk`` does.
    """
    top = os.fspath(root)
    pending = [top]
    while pending:
        folder = pending.pop()
        try:
            subfolders, files = list_folder(folder)
        except OSError:
            if unreadable is not None:
                unreadable.append(folder)
            continue
        if folder != top and is_data_folder(subfolders, files):
            if data_folders is not None:
                data_folders.append(folder)
            continue
        yield folder, subfolders, files
        pending.extend(os.path.join(folder, name) for name in reversed(subfolders))


def list_folder(folder: str) -> tuple[list[str], list[str]]:
    """List one folder: its subfolders that are not a link or a junction, and the rest.

    Args:
        folder: the folder.

    Returns:
        The names of the subfolders and the names of the other entries (a link to a file among them).

    Raises:
        OSError: if the folder cannot be listed.
    """
    with os.scandir(folder) as listing:
        entries = list(listing)
    subfolders: list[str] = []
    files: list[str] = []
    for entry in entries:
        if not is_folder(entry):
            files.append(entry.name)
        elif not (entry.is_symlink() or entry.is_junction()):
            subfolders.append(entry.name)
    return subfolders, files


def is_data_folder(subfolders: list[str], files: list[str]) -> bool:
    """Tell whether a folder is a data folder of this app (the one in use or another), by what it holds.

    Args:
        subfolders: the names of its subfolders.
        files: the names of its other entries.

    Returns:
        True when it holds ``workspace.json`` and the folder of the projects.
    """
    return DATA_FOLDER_FILE in files and DATA_FOLDER_SUBFOLDER in subfolders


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
