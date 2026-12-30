"""Stop a pip the server left running when it was killed, and clean what that pip left behind.

While a pip of an installation runs, its pid and start time are written in a marker file under the home of
the application. A server that ends normally stops pip itself (the job is cancelled). A server killed hard
cannot, so pip keeps running and may leave a half-written wheel. At the next start ``sweep`` stops that pip
with every process it started, when the process is still the same one, and removes the empty wheels in the
pip cache and in the managed environment.
"""

import json
import logging
from pathlib import Path

import psutil

from continuous_learning.core.process_tree import kill_tree
from continuous_learning.core.storage import JsonObject

LOGGER = logging.getLogger(__name__)

MARKER = "pip-running.json"  # in the ``cache`` folder of the home of the application
KILL_WAIT = 5.0  # seconds a leftover pip gets to stop before it is killed
SAME_START = 1.0  # seconds the start time of a process may differ from the recorded one


def marker_path(root: Path) -> Path:
    """Give the marker file of the running pip.

    Args:
        root: the home of the application.

    Returns:
        ``<home>/cache/pip-running.json``.
    """
    return root / "cache" / MARKER


def track(marker: Path, pid: int) -> None:
    """Record the pip that runs, so a later start can stop it if the server dies first.

    Args:
        marker: the marker file.
        pid: the process id of pip.
    """
    try:
        started = psutil.Process(pid).create_time()
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(json.dumps({"pid": pid, "started": started}), encoding="utf-8")
    except (OSError, psutil.Error) as error:
        LOGGER.warning("the running pip could not be recorded (%s)", error)


def untrack(marker: Path) -> None:
    """Forget the pip once it ended.

    Args:
        marker: the marker file.
    """
    marker.unlink(missing_ok=True)


def read_marker(marker: Path) -> JsonObject | None:
    """Read the marker file.

    Args:
        marker: the marker file.

    Returns:
        The recorded ``pid`` and ``started``, or None when there is none or it is unreadable.
    """
    try:
        data = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if isinstance(data, dict) and isinstance(data.get("pid"), int) and isinstance(data.get("started"), float):
        return data
    return None


def stop_leftover(marker: Path) -> bool:
    """Stop the pip a marker names, when that process is still the one that was recorded.

    Args:
        marker: the marker file; it is removed.

    Returns:
        True when a pip was running and was stopped.
    """
    data = read_marker(marker)
    untrack(marker)
    if data is None:
        return False
    try:
        alive = psutil.Process(int(data["pid"]))
        same = abs(alive.create_time() - float(data["started"])) < SAME_START
    except psutil.Error:
        return False
    if not same:  # the pid went to another process meanwhile
        return False
    kill_tree(alive.pid, KILL_WAIT)
    return True


def empty_wheels(root: Path) -> list[Path]:
    """List the empty wheel files in the pip cache and in the top folder of the packages of the environment.

    Args:
        root: the home of the application.

    Returns:
        The empty ``.whl`` files.
    """
    env = root / "envs" / "ml"
    folders = [env / "Lib" / "site-packages", *env.glob("lib/python*/site-packages")]
    found = [item for folder in folders for item in folder.glob("*.whl")]
    found.extend((root / "cache" / "pip" / "wheels").rglob("*.whl"))
    return [item for item in found if item.is_file() and item.stat().st_size == 0]


def sweep(root: Path) -> list[Path]:
    """Stop the pip of a server that was killed and remove the empty wheels it left.

    Args:
        root: the home of the application.

    Returns:
        The files removed.
    """
    if stop_leftover(marker_path(root)):
        LOGGER.warning("stopped a pip left running by a server that did not end normally")
    removed = []
    for item in empty_wheels(root):
        try:
            item.unlink()
        except OSError as error:
            LOGGER.warning("could not remove %s (%s)", item.name, error)
        else:
            removed.append(item)
    return removed
