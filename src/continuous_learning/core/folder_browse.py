"""Listing one folder for the picker of the import dialogs, and nothing else.

A web page cannot read a real path from the computer, so the dialogs ask the server (which runs on that
computer) to list the folder the person is looking at. The listing is read-only and shallow: the subfolders of
one folder and, when a kind of file is wanted, the files of that kind, each with the time it changed; no size,
owner or content. Hidden and system folders are left out, so what is shown is what a file manager shows by
default. Only a folder the person browses to is listed: a path must be absolute, and nothing below it is read
until the person opens it.
"""

import os
import stat
import string
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from continuous_learning.core.errors_data import FolderNotFound, FolderNotReadable
from continuous_learning.core.system_folders import require_reachable, system_roots

# The kinds of file the picker can ask for, and their extensions ("all": any file). The images and the videos
# are the ones an import reads (``projects.image_records.EXTENSIONS``, ``data.importing.video_ingest``).
FILE_KINDS: dict[str, tuple[str, ...]] = {
    "images": (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"),
    "videos": (".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".mpg", ".mpeg", ".wmv"),
    "csv": (".csv",),
    "json": (".json",),
    "xml": (".xml",),
    "zip": (".zip",),
    "all": (),
}
# A folder with more entries than this is cut, and the listing says so
MAX_ENTRIES = 2000
FOLDER = "folder"
FILE = "file"
_HIDDEN_OR_SYSTEM = getattr(stat, "FILE_ATTRIBUTE_HIDDEN", 0) | getattr(stat, "FILE_ATTRIBUTE_SYSTEM", 0)


@dataclass(frozen=True)
class FolderEntry:
    """One line of a listing: a subfolder, a drive or a wanted file.

    ``modified`` is the time it last changed (ISO 8601, UTC; None for a drive or when the system cannot say).
    """

    name: str
    path: str
    kind: str
    modified: str | None = None


@dataclass(frozen=True)
class Listing:
    """What the picker shows.

    ``path`` is the folder listed (empty for the list of drives), ``parent`` the folder above it (None at the
    root of a drive, of ``/`` or in the list of drives), ``home`` the home folder of the person,
    ``drives`` the drives (Windows only, else empty), ``truncated`` whether the folder had more entries
    than ``MAX_ENTRIES`` and ``empty`` whether it has nothing at all in it, hidden entries and files of any
    kind included (an export needs a new or empty folder).
    """

    path: str
    parent: str | None
    home: str
    drives: list[str]
    entries: list[FolderEntry]
    truncated: bool
    empty: bool = False


def list_drives() -> list[str]:
    r"""List the drives of a Windows computer.

    Returns:
        The roots such as ``C:\\`` that exist; an empty list on any other system.
    """
    if os.name != "nt":
        return []
    if hasattr(os, "listdrives"):
        return sorted(os.listdrives())
    return [root for root in (f"{letter}:\\" for letter in string.ascii_uppercase) if os.path.isdir(root)]


def _is_hidden(entry: os.DirEntry[str], system: set[str]) -> bool:
    """Tell whether a folder is hidden or belongs to the operating system.

    Args:
        entry: the directory entry.
        system: the normalised system roots.

    Returns:
        True for a name that starts with a dot, a Windows hidden or system attribute, or a system root.
    """
    if entry.name.startswith("."):
        return True
    try:
        attributes = getattr(entry.stat(follow_symlinks=False), "st_file_attributes", 0)
    except OSError:
        return True
    return bool(attributes & _HIDDEN_OR_SYSTEM) or os.path.normcase(entry.path) in system


def _entry_kind(entry: os.DirEntry[str], extensions: tuple[str, ...] | None) -> str | None:
    """Say whether a directory entry belongs in the listing.

    Args:
        entry: the directory entry.
        extensions: the extensions of the wanted files (with the dot; empty for any file), or None when only
            folders are wanted.

    Returns:
        ``folder``, ``file`` or None when it is neither a folder nor a wanted file.
    """
    try:
        if entry.is_dir():
            return FOLDER
        if extensions is not None and entry.name.lower().endswith(extensions or "") and entry.is_file():
            return FILE
    except OSError:
        return None
    return None


def _details(entry: os.DirEntry[str], kind: str) -> FolderEntry:
    """Make the line of one entry, with the time it changed.

    Args:
        entry: the directory entry.
        kind: ``folder`` or ``file``.

    Returns:
        The line; without time when the system does not give it.
    """
    try:
        info = entry.stat()
    except OSError:
        return FolderEntry(entry.name, entry.path, kind)
    modified = datetime.fromtimestamp(info.st_mtime, UTC).isoformat(timespec="seconds")
    return FolderEntry(entry.name, entry.path, kind, modified)


def _scan(folder: str, extensions: tuple[str, ...] | None) -> tuple[list[FolderEntry], bool, bool]:
    """Read one folder.

    Args:
        folder: the absolute path.
        extensions: the extensions of the wanted files (empty for any file), or None.

    Returns:
        The entries (folders first, each group by name without case), whether the folder was cut and
        whether it has nothing at all in it.

    Raises:
        FolderNotFound: if it does not exist or is not a folder.
        FolderNotReadable: if it cannot be read.
    """
    if not os.path.isdir(folder):
        raise FolderNotFound(folder)
    system = {os.path.normcase(str(root.resolve())) for root in system_roots()}
    found: list[tuple[os.DirEntry[str], str]] = []
    empty = True
    try:
        with os.scandir(folder) as scan:
            for entry in scan:
                empty = False
                kind = _entry_kind(entry, extensions)
                if kind is None or (kind == FOLDER and _is_hidden(entry, system)):
                    continue
                if kind == FILE and entry.name.startswith("."):
                    continue
                found.append((entry, kind))
    except OSError as problem:
        raise FolderNotReadable(folder) from problem
    found.sort(key=lambda item: (item[1] != FOLDER, item[0].name.casefold()))
    kept = [_details(entry, kind) for entry, kind in found[:MAX_ENTRIES]]
    return kept, len(found) > MAX_ENTRIES, empty


def browse(
    path: str | None = None, files: str | None = None, drives: bool = False, home: Path | None = None
) -> Listing:
    """List one folder, the list of drives, or the home folder.

    Args:
        path: the absolute path of the folder; empty or None starts at the home folder.
        files: a key of ``FILE_KINDS`` to list the files of that kind too, or None for folders only.
        drives: True to list the drives instead of a folder (Windows; elsewhere the home folder is listed).
        home: the home folder (default: the one of the person running the app).

    Returns:
        The listing.

    Raises:
        FolderNotFound: if the path is not absolute, does not exist or is not a folder.
        FolderNotReadable: if the folder cannot be read.
        PathUnreachable: if the path is on a network share that does not answer in time.
    """
    base = str(home if home is not None else Path.home())
    roots = list_drives()
    extensions = FILE_KINDS.get(files) if files else None
    if drives and roots:
        return Listing("", None, base, roots, [FolderEntry(root, root, FOLDER) for root in roots], False)
    wanted = path or base
    if not os.path.isabs(wanted):
        raise FolderNotFound(wanted)
    folder = os.path.normpath(wanted)
    require_reachable(Path(folder), wanted)  # a silent share is refused in seconds
    entries, truncated, empty = _scan(folder, extensions)
    parent = os.path.dirname(folder)
    return Listing(folder, parent if parent != folder else None, base, roots, entries, truncated, empty)
