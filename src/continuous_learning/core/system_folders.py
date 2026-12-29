r"""Telling that a folder chosen for an import or an export is a system folder or the root of a drive.

Importing the Windows folder or exporting into ``/usr`` is almost always a slip: the import would walk
hundreds of thousands of files that are not photos, and the export may be refused or may mix files with
the system's.
It is not forbidden (someone may keep photos in a folder under ``/usr/share``): the API answers with a
warning code (``folder_is_system`` or ``folder_is_drive_root``) unless the request says it was confirmed, and
the interface asks the person to press the button again. Every typed path is a full path
(``absolute_path``): a relative one would be read from, or written to, where the app runs. A path on a
network share (``\\host\share``) is refused at once when the share does not answer within
``SHARE_TIMEOUT`` seconds, instead of blocking the request while Windows gives up on it.
"""

import os
import threading
from pathlib import Path, PurePath

from continuous_learning.core.errors_data import (
    ExportFolderInsideWorkspace,
    FolderIsDriveRoot,
    FolderIsSystem,
    FolderNotAbsolute,
    PathUnreachable,
)

SHARE_TIMEOUT = 2.0  # seconds a network share has to answer

# Folders that belong to the operating system, with everything below them (Linux, macOS)
POSIX_SYSTEM: tuple[str, ...] = (
    "/bin",
    "/sbin",
    "/usr",
    "/lib",
    "/lib32",
    "/lib64",
    "/etc",
    "/boot",
    "/dev",
    "/proc",
    "/sys",
    "/System",
    "/Library",
    "/Applications",
    "/private/etc",
    "/private/var/db",
)
# Environment variables that name system folders of Windows
WINDOWS_VARIABLES: tuple[str, ...] = (
    "SystemRoot",
    "windir",
    "ProgramFiles",
    "ProgramFiles(x86)",
    "ProgramW6432",
    "ProgramData",
)


def system_roots() -> list[Path]:
    """List the system folders.

    Returns:
        The folders of ``POSIX_SYSTEM`` that exist and, on Windows, the ones the environment names.
    """
    roots = [Path(item) for item in POSIX_SYSTEM if Path(item).is_dir()]
    for name in WINDOWS_VARIABLES:
        value = os.environ.get(name)
        if value:
            roots.append(Path(value))
    return roots


def _inside(path: Path, root: Path) -> bool:
    """Tell whether a path is a folder or is below it, comparing as the file system does.

    Args:
        path: the resolved path.
        root: the folder.

    Returns:
        True when ``path`` is ``root`` or in it.
    """
    wanted, base = os.path.normcase(str(path)), os.path.normcase(str(root.resolve()))
    return wanted == base or wanted.startswith(base.rstrip("\\/") + os.sep)


def folder_warning(path: str) -> str | None:
    """Say why a folder deserves a second thought.

    Args:
        path: the folder as typed (``~`` is expanded; it need not exist, as for a new export folder).

    Returns:
        ``drive_root`` for the root of a drive (a letter and colon, or ``/``), ``system`` for a system folder
        or anything below it, else None.
    """
    folder = Path(path).expanduser().resolve()
    if folder == Path(folder.anchor):
        return "drive_root"
    if any(_inside(folder, root) for root in system_roots()):
        return "system"
    return None


def ensure_outside_workspace(folder: Path, workspace_root: Path, typed: str) -> None:
    """Refuse the data folder of the app and everything in it, for an import or an export.

    Args:
        folder: the folder; it need not exist (a new export folder), and is resolved here.
        workspace_root: the folder of the workspace.
        typed: the folder as typed, for the error.

    Raises:
        ExportFolderInsideWorkspace: if the folder is the workspace or is inside it.
    """
    if _inside(folder.resolve(), workspace_root):
        raise ExportFolderInsideWorkspace(typed)


def _probe_share(share: str, answer: list[bool]) -> None:
    r"""Look at a network share (run in a thread, as Windows may take many seconds to give up on one).

    Args:
        share: the share, ``\\host\share``.
        answer: receives whether it exists.
    """
    answer.append(os.path.exists(share))


def require_reachable(path: PurePath, typed: str) -> None:
    """Refuse a path on a network share that does not answer in time; any other path passes untouched.

    Args:
        path: the path, absolute.
        typed: the path as typed, for the error.

    Raises:
        PathUnreachable: if its share does not answer within ``SHARE_TIMEOUT`` seconds, or does not exist.
    """
    share = path.drive
    if not share.startswith(("\\\\", "//")):
        return
    answer: list[bool] = []
    probe = threading.Thread(target=_probe_share, args=(share, answer), daemon=True)
    probe.start()
    probe.join(SHARE_TIMEOUT)
    if not answer or not answer[0]:
        raise PathUnreachable(typed)


def absolute_path(typed: str) -> Path:
    """Read a typed folder or file, which must be a full path (``~`` is expanded).

    Args:
        typed: the path as typed.

    Returns:
        The path, not resolved.

    Raises:
        FolderNotAbsolute: if it is relative (it would be read from where the app runs).
        PathUnreachable: if it is on a network share that does not answer.
    """
    path = Path(typed).expanduser()
    if not path.is_absolute():
        raise FolderNotAbsolute(typed)
    require_reachable(path, typed)
    return path


def ensure_confirmed(path: str, confirmed: bool) -> None:
    """Refuse a system folder or a drive root that the person did not confirm.

    Args:
        path: the folder as typed.
        confirmed: True when the request says the person was warned and wants to go on.

    Raises:
        FolderIsDriveRoot: if it is the root of a drive and ``confirmed`` is False.
        FolderIsSystem: if it is a system folder (or in one) and ``confirmed`` is False.
        PathUnreachable: if it is on a network share that does not answer.
    """
    require_reachable(Path(path).expanduser(), path)
    if confirmed:
        return
    kind = folder_warning(path)
    if kind == "drive_root":
        raise FolderIsDriveRoot(path)
    if kind == "system":
        raise FolderIsSystem(path)
