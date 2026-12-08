"""The files of the managed ML environment: which folder may be deleted, and deleting it safely.

Only ``<home>/envs/ml`` is ever deleted, and only when it is a real folder inside the home of the application:
the folder is resolved (``resolve()``) and must stay under the resolved home, and a folder that is itself a
symbolic link or a junction is refused, so nothing outside the home is reached. ``shutil.rmtree`` removes a
link found inside the folder without entering it.

Before files are removed every process whose Python is in the environment is stopped (a worker left idle):
on Windows a loaded ``.pyd`` cannot be deleted. A removal that still finds a locked file stops them again and
tries once more.
"""

import logging
import os
import shutil
import stat
import time
from collections.abc import Callable
from pathlib import Path

import psutil

from continuous_learning.core.errors_install import MlEnvExternal
from continuous_learning.ml.envs.envs import env_dir

LOGGER = logging.getLogger(__name__)

ATTEMPTS = 3  # tries to remove a folder whose files a process still held
RETRY_WAIT = 1.0  # seconds between two tries
KILL_WAIT = 5.0  # seconds to wait for the stopped processes to disappear


def safe_env_dir(root: Path) -> Path:
    """Give the folder of the managed environment once it is known to be safe to delete.

    Args:
        root: the home of the application.

    Returns:
        The resolved ``<home>/envs/ml``.

    Raises:
        MlEnvExternal: if the folder is a symbolic link or a junction, or resolves outside the home.
    """
    folder = env_dir(root)
    if folder.is_symlink() or folder.is_junction():
        LOGGER.error("the ML environment folder is a link; it is not deleted")
        raise MlEnvExternal
    resolved = folder.resolve()
    if not resolved.is_relative_to(root.resolve()) or resolved == root.resolve():
        LOGGER.error("the ML environment folder is outside the home of the application; it is not deleted")
        raise MlEnvExternal
    return resolved


def same_or_inside(path: str, folder: Path) -> bool:
    """Tell whether a path is a folder or inside it, ignoring case where the system does.

    Args:
        path: the path of a file.
        folder: the resolved folder.

    Returns:
        True when the path lies in the folder.
    """
    try:
        found = Path(os.path.normcase(os.path.realpath(path)))
    except (OSError, ValueError):
        return False
    return found.is_relative_to(Path(os.path.normcase(str(folder))))


def stop_env_processes(folder: Path) -> int:
    """Stop every process whose program is in the environment (idle workers), never the server itself.

    Args:
        folder: the resolved folder of the environment.

    Returns:
        How many processes were stopped.
    """
    victims: list[psutil.Process] = []
    for process in psutil.process_iter(["exe"]):
        exe = process.info.get("exe")
        if process.pid != os.getpid() and exe and same_or_inside(exe, folder):
            victims.append(process)
    for victim in victims:
        try:
            victim.kill()
        except psutil.Error:
            continue
    if victims:
        psutil.wait_procs(victims, timeout=KILL_WAIT)
        LOGGER.info("stopped %d processes of the ML environment", len(victims))
    return len(victims)


def writable_again(function: Callable[[str], object], path: str, error: BaseException) -> None:
    """Make a read-only file writable and remove it again (``onexc`` of ``shutil.rmtree``).

    Args:
        function: the removal that failed.
        path: the file.
        error: why it failed; raised again when the file was not read-only.

    Raises:
        BaseException: the error, when making the file writable does not help.
    """
    if not isinstance(error, PermissionError):
        raise error
    os.chmod(path, stat.S_IWRITE)
    function(path)


def remove_env_dir(folder: Path) -> None:
    """Delete the folder of the environment, stopping its processes before each try.

    Args:
        folder: the resolved folder (``safe_env_dir``).

    Raises:
        OSError: if a file is still held after the last try.
    """
    for attempt in range(1, ATTEMPTS + 1):
        stop_env_processes(folder)
        if not folder.exists():
            return
        try:
            shutil.rmtree(folder, onexc=writable_again)
            return
        except OSError as error:
            LOGGER.warning("removing the ML environment, try %d: %s", attempt, error)
            if attempt == ATTEMPTS:
                raise
            time.sleep(RETRY_WAIT)
