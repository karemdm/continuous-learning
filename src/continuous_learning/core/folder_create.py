"""Creating one new folder from the picker of the export dialogs, and nothing else.

An export goes to a new or empty folder, so the picker offers to make one where the person is browsing. Only
one plain name is accepted (no separator, no ``..``, nothing Windows refuses), the folder is made directly in
the folder being browsed, never replaces anything, and never lands in the data folder of the app. A system
folder is not refused here: the export that uses the folder warns about it, and the system itself refuses
most writes there.
"""

import errno
import os
import re
from pathlib import Path

from continuous_learning.core.errors_data import (
    ExportFolderInsideWorkspace,
    ExportFolderNotWritable,
    FolderExists,
    FolderNameInvalid,
    FolderNotFound,
)

# The longest name a folder may have on the common file systems
MAX_NAME = 255
# Characters Windows refuses in a name, the separators of every system and the control characters
_FORBIDDEN = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
# Names Windows keeps for devices, with or without an extension
_RESERVED = re.compile(r"^(con|prn|aux|nul|com[0-9]|lpt[0-9])(\..*)?$", re.IGNORECASE)


def clean_folder_name(name: str) -> str:
    """Check the name typed for a new folder.

    Args:
        name: the name as typed.

    Returns:
        The name without spaces at the ends.

    Raises:
        FolderNameInvalid: if it is empty, longer than ``MAX_NAME``, ``.`` or ``..``, has a separator or a
            character Windows refuses, ends with a dot, or is a name Windows keeps for a device.
    """
    text = name.strip()
    if (
        not text
        or len(text) > MAX_NAME
        or text in (".", "..")
        or _FORBIDDEN.search(text)
        or text.endswith(".")
        or _RESERVED.match(text)
    ):
        raise FolderNameInvalid(name)
    return text


def _inside(path: Path, root: Path) -> bool:
    """Tell whether a resolved path is a folder or below it.

    Args:
        path: the resolved path.
        root: the resolved folder.

    Returns:
        True when ``path`` is ``root`` or in it.
    """
    return path == root or root in path.parents


def create_folder(parent: str, name: str, workspace_root: Path) -> str:
    """Make one new, empty folder inside a folder that exists.

    Args:
        parent: the absolute path of the folder being browsed.
        name: the name of the new folder (one plain name).
        workspace_root: the data folder of the app; nothing is created in it.

    Returns:
        The absolute path of the new folder.

    Raises:
        FolderNameInvalid: if the name is not one plain folder name.
        FolderNotFound: if the parent is not absolute, does not exist or is not a folder.
        ExportFolderInsideWorkspace: if the new folder would be in the data folder of the app.
        FolderExists: if a folder or a file of that name is already there.
        ExportFolderNotWritable: if the system refuses to create it (permissions, a full disk, a lock).
    """
    clean = clean_folder_name(name)
    if not os.path.isabs(parent) or not os.path.isdir(parent):
        raise FolderNotFound(parent)
    base = Path(parent).resolve()
    target = base / clean
    if _inside(target, workspace_root.resolve()):
        raise ExportFolderInsideWorkspace(str(target))
    try:
        target.mkdir()
    except FileExistsError as error:
        raise FolderExists(str(target)) from error
    except OSError as error:
        if error.errno in (errno.EINVAL, errno.ENAMETOOLONG):
            raise FolderNameInvalid(name) from error
        raise ExportFolderNotWritable(str(base)) from error
    return str(target)
