"""The quick places on the left of the picker of paths: the folders a system file dialog puts there.

They are the home folder and its Desktop, Documents, Downloads and Pictures folders, read where the system
keeps their real (often translated) path: the known folders of Windows, the user directories of the XDG
standard on Linux (``~/.config/user-dirs.dirs``) and the fixed names of macOS. Then come the drives of
Windows, the volumes mounted on Linux (``/media``, ``/run/media``, ``/mnt``) and macOS (``/Volumes``), and
``/data`` when it exists (the folder of the app in its Docker image). Only folders that exist are given, and
nothing is read inside them.
"""

import ctypes
import os
import sys
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from continuous_learning.core.folder_browse import list_drives

HOME = "home"
DESKTOP = "desktop"
DOCUMENTS = "documents"
DOWNLOADS = "downloads"
PICTURES = "pictures"
DRIVE = "drive"
VOLUME = "volume"
DATA = "data"
# The folders of the person, in the order a file dialog shows them
USER_FOLDERS: tuple[str, ...] = (DESKTOP, DOCUMENTS, DOWNLOADS, PICTURES)
# The known folder ids of Windows
WINDOWS_IDS: dict[str, str] = {
    DESKTOP: "B4BFCC3A-DB2C-424C-B029-7FE99A87C641",
    DOCUMENTS: "FDD39AD0-238F-46AF-ADB4-6C85480369C7",
    DOWNLOADS: "374DE290-123F-4565-9164-39C4925E467B",
    PICTURES: "33E28130-4E1E-4676-835A-98395C3BC3BB",
}
# The keys of ~/.config/user-dirs.dirs (XDG user directories)
XDG_KEYS: dict[str, str] = {
    DESKTOP: "XDG_DESKTOP_DIR",
    DOCUMENTS: "XDG_DOCUMENTS_DIR",
    DOWNLOADS: "XDG_DOWNLOAD_DIR",
    PICTURES: "XDG_PICTURES_DIR",
}
# The English names, used on macOS and when Linux has no user-dirs file
PLAIN_NAMES: dict[str, str] = {
    DESKTOP: "Desktop",
    DOCUMENTS: "Documents",
    DOWNLOADS: "Downloads",
    PICTURES: "Pictures",
}
DATA_FOLDER = "/data"


@dataclass(frozen=True)
class Place:
    """One quick place: ``key`` says what it is (the interface names it), ``name`` the end of its path."""

    key: str
    name: str
    path: str


def windows_known_folder(key: str) -> str | None:
    """Ask Windows for the real path of one known folder (it may be moved or translated).

    Args:
        key: one of ``USER_FOLDERS``.

    Returns:
        The path, or None when Windows does not give one.
    """
    library = getattr(ctypes, "windll", None)
    if library is None:
        return None
    folder_id = ctypes.create_string_buffer(uuid.UUID(WINDOWS_IDS[key]).bytes_le, 16)
    found = ctypes.c_wchar_p()
    if library.shell32.SHGetKnownFolderPath(folder_id, 0, None, ctypes.byref(found)) != 0:
        return None
    try:
        return found.value
    finally:
        library.ole32.CoTaskMemFree(found)


def windows_folders(home: Path, known: Callable[[str], str | None]) -> dict[str, str]:
    """Find the folders of the person on Windows.

    Args:
        home: the home folder.
        known: gives the path of a known folder (the system call, replaced in tests).

    Returns:
        The path of each folder Windows gives, else the plain English name in the home folder.
    """
    return {key: known(key) or str(home / PLAIN_NAMES[key]) for key in USER_FOLDERS}


def xdg_folders(home: Path, config: Path) -> dict[str, str]:
    """Read the folders of the person from the XDG user directories file of Linux.

    Args:
        home: the home folder (``$HOME`` in the file).
        config: the configuration folder (``$XDG_CONFIG_HOME``, else ``~/.config``).

    Returns:
        The path of each folder; the plain English name in the home folder when the file does not name it.
        A folder set to the home folder itself (the way the standard turns one off) is left out.
    """
    named: dict[str, str] = {}
    try:
        lines = (config / "user-dirs.dirs").read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError):
        lines = []
    for line in lines:
        key, _, value = line.partition("=")
        named[key.strip()] = value.strip().strip('"').replace("$HOME", str(home))
    found: dict[str, str] = {}
    for key in USER_FOLDERS:
        path = named.get(XDG_KEYS[key], str(home / PLAIN_NAMES[key]))
        if os.path.isabs(path) and os.path.normpath(path) != os.path.normpath(str(home)):
            found[key] = path
    return found


def mounted_volumes(platform: str, user: str) -> list[str]:
    """List the volumes mounted where Linux and macOS put them (USB sticks, disks, shares, Docker mounts).

    Args:
        platform: ``sys.platform``.
        user: the name of the person (Linux mounts removable disks in ``/media/<user>``).

    Returns:
        The mount points, by name; on macOS every entry of ``/Volumes`` but the one that is the system disk.
    """
    if platform == "darwin":
        parents = ["/Volumes"]
    else:
        parents = [f"/media/{user}", f"/run/media/{user}", "/media", "/mnt"]
    found: list[str] = []
    for parent in parents:
        try:
            names = sorted(os.listdir(parent), key=str.casefold)
        except OSError:
            continue
        for name in names:
            path = os.path.join(parent, name)
            if platform == "darwin" and os.path.realpath(path) == "/":
                continue
            if path not in found and os.path.isdir(path) and (platform == "darwin" or os.path.ismount(path)):
                found.append(path)
    return found


def _user_folders(platform: str, home: Path) -> dict[str, str]:
    """Find the folders of the person on this system.

    Args:
        platform: ``sys.platform``.
        home: the home folder.

    Returns:
        The path of each folder found, by key.
    """
    if platform == "win32":
        return windows_folders(home, windows_known_folder)
    if platform == "darwin":
        return {key: str(home / PLAIN_NAMES[key]) for key in USER_FOLDERS}
    config = Path(os.environ.get("XDG_CONFIG_HOME") or home / ".config")
    return xdg_folders(home, config)


def quick_places(home: Path | None = None, platform: str = sys.platform) -> list[Place]:
    """List the quick places of the picker, the ones that exist only.

    Args:
        home: the home folder (default: the one of the person running the app).
        platform: ``sys.platform`` (a test gives another).

    Returns:
        The home folder, the folders of the person, the drives (Windows), the mounted volumes (Linux, macOS)
        and ``/data``, in that order, without a path twice.
    """
    base = home if home is not None else Path.home()
    candidates = [(HOME, str(base))]
    candidates += [(key, path) for key, path in _user_folders(platform, base).items()]
    if platform == "win32":
        candidates += [(DRIVE, root) for root in list_drives()]
    else:
        user = os.environ.get("USER") or base.name
        candidates += [(VOLUME, path) for path in mounted_volumes(platform, user)]
        candidates.append((DATA, DATA_FOLDER))
    places: list[Place] = []
    seen: set[str] = set()
    for key, path in candidates:
        folder = os.path.normpath(path)
        if os.path.normcase(folder) in seen or not os.path.isdir(folder):
            continue
        seen.add(os.path.normcase(folder))
        places.append(Place(key, os.path.basename(folder.rstrip("\\/")) or folder, folder))
    return places
