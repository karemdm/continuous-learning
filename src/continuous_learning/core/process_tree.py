"""Stop a process with all the processes it started."""

import psutil

KILL_TIMEOUT = 5.0  # seconds to wait for terminated processes before killing them


def kill_tree(pid: int, timeout: float = KILL_TIMEOUT) -> None:
    """Stop a process and all its descendants: terminate, wait, then kill what is left.

    Args:
        pid: the root process.
        timeout: seconds to wait after terminating.
    """
    try:
        root = psutil.Process(pid)
        processes = [*root.children(recursive=True), root]
    except psutil.NoSuchProcess:
        return
    for process in processes:
        try:
            process.terminate()
        except psutil.NoSuchProcess:
            continue
    _, alive = psutil.wait_procs(processes, timeout=timeout)
    for process in alive:
        try:
            process.kill()
        except psutil.NoSuchProcess:
            continue
