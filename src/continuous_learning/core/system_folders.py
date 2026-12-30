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

Telling whether a path is inside a folder (the data folder of the app above all) does not trust the spelling
of the path: on Windows the ``\\?\`` and ``\\.\`` prefixes are taken off and an administrative share of
this computer (``\\localhost\C$``) is read as its drive (``plain_path``), and a path whose text is outside
the folder is still inside it when one of its folders is the same folder on disk (a junction, a short name, a
share of this computer). ``network_share`` names the share of a path on another computer, so a reader of paths
written by someone else (the rows of a CSV) can leave it alone instead of making Windows connect to it.
"""

import ipaddress
import os
import socket
import threading
from pathlib import Path, PurePath, PureWindowsPath

from continuous_learning.core.errors_data import (
    ExportFolderInsideWorkspace,
    FolderIsDriveRoot,
    FolderIsSystem,
    FolderNotAbsolute,
    PathUnreachable,
)

SHARE_TIMEOUT = 2.0  # seconds a network share has to answer
WINDOWS = os.name == "nt"  # paths are read as Windows writes them (drives, shares, device prefixes)
DEVICE_PREFIXES: tuple[str, ...] = ("\\\\?\\", "\\\\.\\")  # \\?\ and \\.\ before a full path
UNC_MARK = "UNC\\"  # after a device prefix: a share follows (\\?\UNC\host\share)
LOCAL_HOSTS: tuple[str, ...] = ("localhost",)  # names of this computer besides its own and loopback addresses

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


def _local_host(host: str) -> bool:
    """Tell whether the host of a share is this computer.

    Args:
        host: the host as written in the share.

    Returns:
        True for ``localhost``, the name of this computer or a loopback address.
    """
    name = host.lower()
    if name in LOCAL_HOSTS or name == socket.gethostname().lower():
        return True
    try:
        return ipaddress.ip_address(name).is_loopback
    except ValueError:
        return False


def plain_text(text: str) -> str:
    r"""Write a Windows path without a device prefix, and a local administrative share as its drive.

    Args:
        text: the path (``/`` is read as ``\``).

    Returns:
        ``\\?\C:\a`` and ``\\.\C:\a`` give ``C:\a``, ``\\?\UNC\host\share\a`` gives
        ``\\host\share\a`` and ``\\localhost\C$\a`` gives ``C:\a``; any other path is returned with
        ``\`` separators. A device prefix before something that is neither a drive nor a share is kept.
    """
    text = text.replace("/", "\\")
    if text[:4] in DEVICE_PREFIXES:
        rest = text[4:]
        if rest[: len(UNC_MARK)].upper() == UNC_MARK:
            text = "\\\\" + rest[len(UNC_MARK) :]
        elif PureWindowsPath(rest).drive[1:] == ":":
            text = rest
    drive = PureWindowsPath(text).drive
    if drive.startswith("\\\\"):
        host, _, share = drive[2:].partition("\\")
        if len(share) == 2 and share[0].isalpha() and share[1] == "$" and _local_host(host):
            text = f"{share[0].upper()}:" + (text[len(drive) :] or "\\")
    return text


def plain_path(path: PurePath | str) -> Path:
    """Write a path as ``plain_text`` does on Windows; elsewhere the path is taken as it is.

    Args:
        path: the path.

    Returns:
        The path, plain on Windows.
    """
    return Path(plain_text(str(path))) if WINDOWS else Path(path)


def share_of(text: str) -> str | None:
    r"""Name the share of another computer that a Windows path is on.

    Args:
        text: the path.

    Returns:
        The share in lower case (``\\host\share``) after ``plain_text``, or None for a path of this
        computer (a drive, or an administrative share of it).
    """
    drive = PureWindowsPath(plain_text(text)).drive
    return drive.lower() if drive.startswith("\\\\") else None


def network_share(path: PurePath | str) -> str | None:
    """Name the network share a path is on, without reaching it.

    Args:
        path: the path.

    Returns:
        ``share_of`` on Windows; None elsewhere (a share is then a mounted folder like any other).
    """
    return share_of(str(path)) if WINDOWS else None


def _text_inside(path: Path, root: Path) -> bool:
    """Tell whether the text of a path is a folder or below it, as the file system compares names.

    Args:
        path: the path, resolved and plain.
        root: the folder, resolved and plain.

    Returns:
        True when ``path`` is ``root`` or in it.
    """
    wanted, base = os.path.normcase(str(path)), os.path.normcase(str(root))
    return wanted == base or wanted.startswith(base.rstrip("\\/") + os.sep)


def _same_folder_above(path: Path, root: Path) -> bool:
    """Tell whether the path, or a folder above it, is the folder on disk (whatever its spelling).

    Args:
        path: the path, resolved; it need not exist (its nearest existing folder is compared).
        root: the folder.

    Returns:
        True when one of them is ``root`` by identity (device and file number).
    """
    try:
        wanted = os.stat(root)
    except OSError:
        return False
    if not wanted.st_ino:
        return False
    for item in (path, *path.parents):
        try:
            found = os.stat(item)
        except OSError:
            continue
        if os.path.samestat(found, wanted):
            return True
    return False


def is_inside(path: PurePath | str, root: Path) -> bool:
    """Tell whether a path is a folder or is below it, whatever the spelling of the path.

    Args:
        path: the path; it need not exist (a new export folder).
        root: the folder.

    Returns:
        True when ``path`` is ``root`` or in it, by text once both are resolved and plain, or by identity of
        the path or of a folder above it.
    """
    folder = plain_path(plain_path(path).resolve())
    base = plain_path(root.resolve())
    return _text_inside(folder, base) or _same_folder_above(folder, base)


def folder_warning(path: str) -> str | None:
    """Say why a folder deserves a second thought.

    Args:
        path: the folder as typed (``~`` is expanded; it need not exist, as for a new export folder).

    Returns:
        ``drive_root`` for the root of a drive (a letter and colon, or ``/``), ``system`` for a system folder
        or anything below it, else None.
    """
    folder = plain_path(plain_path(Path(path).expanduser()).resolve())
    if folder == Path(folder.anchor):
        return "drive_root"
    if any(_text_inside(folder, plain_path(root.resolve())) for root in system_roots()):
        return "system"
    return None


def ensure_outside_workspace(folder: Path, workspace_root: Path, typed: str) -> None:
    """Refuse the data folder of the app and everything in it, for an import or an export.

    Args:
        folder: the folder; it need not exist (a new export folder), and is resolved here.
        workspace_root: the folder of the workspace.
        typed: the folder as typed, for the error.

    Raises:
        ExportFolderInsideWorkspace: if the folder is the workspace or is inside it, however it is written
            (``is_inside``).
    """
    if is_inside(folder, workspace_root):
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
