"""How many threads the app uses: a worker on the processor, and the file work of an import or an archive.

The learning pace is a setting of the application (``core/app_settings.py``): ``balanced`` leaves one thread
for the server and the interface, ``fastest`` gives the worker every thread. A worker on another device
gets 0 (it does not set a number). The pace is kept for the whole process and changed with the setting.

Reading, hashing, copying or writing a file is mostly the wait of the disk and releases the interpreter lock,
so a few threads go through the files of an import or an archive several times faster than one. ``in_order``
shares only that work: the job keeps its own state, progress and cancel check on its thread and takes the
results in the order of the files while the threads work a few files ahead.
"""

import os
import threading
from collections import deque
from collections.abc import Callable, Generator, Iterable
from concurrent.futures import Future, ThreadPoolExecutor

MAX_WORKERS = 8
AHEAD_PER_WORKER = 4

BALANCED = "balanced"
FASTEST = "fastest"
PACES = (BALANCED, FASTEST)

_state = {"pace": BALANCED}
_guard = threading.Lock()


def set_pace(pace: str) -> None:
    """Change the learning pace of the process.

    Args:
        pace: ``balanced`` or ``fastest``; any other value is ``balanced``.
    """
    with _guard:
        _state["pace"] = pace if pace in PACES else BALANCED


def pace() -> str:
    """Give the learning pace of the process.

    Returns:
        ``balanced`` or ``fastest``.
    """
    with _guard:
        return _state["pace"]


def cpu_threads(cores: int | None = None) -> int:
    """Give the threads of a worker on the processor.

    Args:
        cores: the threads of the machine; None asks the system.

    Returns:
        Every thread at the ``fastest`` pace, else every thread but one (at least 1).
    """
    total = max(1, cores if cores is not None else os.cpu_count() or 1)
    return total if pace() == FASTEST else max(1, total - 1)


def worker_count() -> int:
    """Choose how many threads the file work of a job uses: the cores but one, from 1 to ``MAX_WORKERS``.

    Returns:
        The number of threads.
    """
    return max(1, min(MAX_WORKERS, (os.cpu_count() or 2) - 1))


def in_order[Item, Result](
    function: Callable[[Item], Result], items: Iterable[Item], name: str = "ahead"
) -> Generator[Result]:
    """Apply a function to the items with a few threads and give the results in the order of the items.

    At most ``worker_count() * AHEAD_PER_WORKER`` items are handed out and not taken yet; those not started
    are dropped when the caller stops taking results (it closes the generator, or leaves a ``for`` over it),
    and the running ones end before the pool closes. The first failure is raised where its result would have
    been taken.

    Args:
        function: the work on one item; it runs on a thread of the pool.
        items: the items, in order.
        name: the start of the names of the threads (``import``, ``archive``).

    Yields:
        The result for each item, in order.
    """
    workers = worker_count()
    upcoming = iter(items)
    pending: deque[Future[Result]] = deque()
    with ThreadPoolExecutor(workers, thread_name_prefix=name) as pool:
        try:
            while True:
                while (
                    len(pending) < workers * AHEAD_PER_WORKER and (item := next(upcoming, None)) is not None
                ):
                    pending.append(pool.submit(function, item))
                if not pending:
                    return
                yield pending.popleft().result()
        finally:
            for future in pending:
                future.cancel()
