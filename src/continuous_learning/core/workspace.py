"""The workspace folder: ``workspace.json``, the id counters and the single-instance ``workspace.lock``.

Only one process may use a workspace at a time. The lock file holds the PID, the host and the start time of
the owner, and the port of an owner that serves the app (so a command tells where the app answers). A lock
whose process is gone, or whose PID now belongs to a process started at another time, is an orphan (a crash
or a power loss) and is taken over; a lock of a live process refuses the second instance.
A takeover holds ``workspace.lock.takeover``, so two processes that found the same orphan never both win.
"""

import contextlib
import hashlib
import json
import os
import socket
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType

import psutil

from continuous_learning.core.errors_projects import WorkspaceInUse
from continuous_learning.core.storage import JsonObject, read_json, utc_now, write_json

WORKSPACE_FILE = "workspace.json"
LOCK_FILE = "workspace.lock"
TAKEOVER_FILE = "workspace.lock.takeover"
TAKEOVER_TIMEOUT = 10.0  # seconds; an older takeover marker was left by a process that crashed
FORMAT_VERSION = 1
START_TOLERANCE = 2.0  # seconds; the process start time is read twice and may differ by rounding
# A new workspace folder is for its owner only: it holds the images, labels and models of every project
PRIVATE_MODE = 0o700


def workspace_key(root: Path) -> str:
    """Give a short key of a workspace folder that tells two folders apart without showing the path.

    Args:
        root: the workspace folder.

    Returns:
        The hex digest of the resolved path, with the case of the file system folded.
    """
    text = os.path.normcase(str(root.expanduser().resolve()))
    return hashlib.sha256(text.encode()).hexdigest()[:16]


@dataclass(frozen=True)
class LockInfo:
    """Who holds a ``workspace.lock``.

    Attributes:
        pid: process id of the owner.
        host: name of the machine of the owner.
        started: start time of the owner process, in seconds since the epoch.
        port: the port the owner serves the app on; None when it serves nothing (a command that runs the app
            inside itself) or when the lock was written without it.
    """

    pid: int
    host: str
    started: float
    port: int | None = None


def current_lock_info() -> LockInfo:
    """Describe this process as a lock owner.

    Returns:
        The PID, host and start time of the running process.
    """
    pid = os.getpid()
    return LockInfo(pid, socket.gethostname(), psutil.Process(pid).create_time())


def read_lock(path: Path) -> LockInfo | None:
    """Read a lock file.

    Args:
        path: the ``workspace.lock`` file.

    Returns:
        The owner, or None when the file is missing, unreadable or does not have the expected fields (a
        damaged lock owns nothing).
    """
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        port = data.get("port")
        return LockInfo(
            int(data["pid"]), str(data["host"]), float(data["started"]), None if port is None else int(port)
        )
    except (OSError, ValueError, KeyError, TypeError):
        return None


def is_alive(info: LockInfo) -> bool:
    """Tell whether the owner of a lock is still running.

    Args:
        info: the owner read from the lock file.

    Returns:
        True when the lock was made on another host (it cannot be checked, so it is respected) or when a
        process with that PID exists and was started at the recorded time.
    """
    if info.host != socket.gethostname():
        return True
    try:
        started = psutil.Process(info.pid).create_time()
    except psutil.Error:
        return False
    return bool(abs(started - info.started) <= START_TOLERANCE)


def served_port(root: Path) -> int | None:
    """Give the port the live holder of a workspace serves the app on.

    Args:
        root: the workspace folder.

    Returns:
        The port written in the lock by a live server; None when the lock is free, an orphan, damaged or held
        by a process that serves nothing.
    """
    info = read_lock(root / LOCK_FILE)
    return info.port if info is not None and is_alive(info) else None


class Workspace:
    """An open workspace, owning its lock.

    Use it as a context manager, or call ``close`` when done. Opening a workspace that another live process
    holds raises ``WorkspaceInUse``.

    Attributes:
        root: the workspace folder.
        port: the port this process serves the app on, written in the lock; None when it serves nothing.
    """

    def __init__(self, root: Path, port: int | None = None) -> None:
        self.root = root
        self.port = port
        self._guard = threading.Lock()
        self._counters: dict[str, int] = {}
        self._created = ""
        self._closed = False

    @classmethod
    def open(cls, root: Path, port: int | None = None) -> "Workspace":
        """Open a workspace, creating the folder and ``workspace.json`` when they do not exist.

        A folder it creates is private to its owner (``PRIVATE_MODE``, where the system has such permissions).

        Args:
            root: the workspace folder.
            port: the port a server answers on, written in the lock; None for a process that serves nothing.

        Returns:
            The open workspace, with its lock held.

        Raises:
            WorkspaceInUse: if another live process holds the lock.
            DamagedFile: if ``workspace.json`` cannot be read.
            UnsupportedFormatVersion: if ``workspace.json`` is newer than this version understands.
        """
        root.mkdir(mode=PRIVATE_MODE, parents=True, exist_ok=True)  # an existing folder keeps its permissions
        workspace = cls(root, port)
        workspace._acquire()
        try:
            workspace._load()
        except BaseException:
            workspace._release()
            raise
        return workspace

    @property
    def lock_path(self) -> Path:
        """The lock file of this workspace.

        Returns:
            ``<root>/workspace.lock``.
        """
        return self.root / LOCK_FILE

    @property
    def file_path(self) -> Path:
        """The ``workspace.json`` file.

        Returns:
            ``<root>/workspace.json``.
        """
        return self.root / WORKSPACE_FILE

    def next_id(self, kind: str, floor: int = 0) -> int:
        """Take the next number of a counter and persist it, so a number is never used twice.

        Args:
            kind: the counter name, for example ``project``.
            floor: the highest number already named on disk; the new number is above it, so a counter that
                restarted (a lost ``workspace.json``) never gives a number of something that exists.

        Returns:
            The new number, starting at 1.
        """
        with self._guard:
            number = max(self._counters.get(kind, 0), floor) + 1
            self._counters[kind] = number
            self._save()
            return number

    def close(self) -> None:
        """Release the lock. Calling it again does nothing."""
        if not self._closed:
            self._release()

    def __enter__(self) -> "Workspace":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def _acquire(self) -> None:
        """Create the lock file, taking over an orphan one.

        Raises:
            WorkspaceInUse: if a live process holds the lock, or wins a race for it.
        """
        for _ in range(3):
            existing = read_lock(self.lock_path)
            if existing is not None and is_alive(existing):
                raise WorkspaceInUse(self.root, existing.pid, existing.host, existing.port)
            try:
                if self.lock_path.exists():
                    self._take_over(existing)
                else:
                    self._create_lock()
            except FileExistsError:
                continue
            return
        owner = read_lock(self.lock_path)
        raise WorkspaceInUse(
            self.root, owner.pid if owner else 0, owner.host if owner else "", owner.port if owner else None
        )

    def _take_over(self, orphan: LockInfo | None) -> None:
        """Replace an orphan lock while holding the takeover marker.

        Args:
            orphan: the owner read from the orphan lock, or None when it was damaged.

        Raises:
            FileExistsError: if another process holds the marker, or replaced the orphan meanwhile.
        """
        marker = self.root / TAKEOVER_FILE
        try:
            os.close(os.open(marker, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except FileExistsError:
            with contextlib.suppress(FileNotFoundError):
                if time.time() - marker.stat().st_mtime > TAKEOVER_TIMEOUT:
                    marker.unlink()
            raise
        try:
            if read_lock(self.lock_path) != orphan:
                raise FileExistsError(self.lock_path)
            self.lock_path.unlink(missing_ok=True)
            self._create_lock()
        finally:
            marker.unlink(missing_ok=True)

    def _create_lock(self) -> None:
        """Write the lock file exclusively.

        Raises:
            FileExistsError: if another process created it first.
        """
        info = current_lock_info()
        fields = {"pid": info.pid, "host": info.host, "started": info.started}
        text = json.dumps(fields if self.port is None else {**fields, "port": self.port})
        descriptor = os.open(self.lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(text)

    def _release(self) -> None:
        """Remove the lock file when this process owns it."""
        self._closed = True
        owner = read_lock(self.lock_path)
        if owner is not None and owner.pid == os.getpid():
            self.lock_path.unlink(missing_ok=True)

    def _load(self) -> None:
        """Read ``workspace.json``, or create it on a new workspace."""
        if self.file_path.exists():
            data = read_json(self.file_path, FORMAT_VERSION)
            self._created = str(data.get("created", ""))
            self._counters = {str(key): int(value) for key, value in data.get("counters", {}).items()}
        else:
            self._created = utc_now()
            self._save()

    def _save(self) -> None:
        """Write ``workspace.json``."""
        data: JsonObject = {
            "format_version": FORMAT_VERSION,
            "created": self._created,
            "counters": self._counters,
        }
        write_json(self.file_path, data)
