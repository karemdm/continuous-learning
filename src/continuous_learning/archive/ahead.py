"""Run the file work of an archive on a few threads while the job takes the results in order.

Reading or writing a small file is mostly the wait of the disk, so a few threads go through the files of an
archive several times faster than one. Only that work is shared: the archive, the manifest, the cleaner, the
progress and the cancel check stay on the thread of the job, which takes the results in the order of the files
(so the archive is the same as one written by a single thread) while the threads work a few files ahead.
"""

from collections import deque
from collections.abc import Callable, Generator, Iterable
from concurrent.futures import Future, ThreadPoolExecutor

from continuous_learning.data.media.image_parallel import AHEAD_PER_WORKER, worker_count


def in_order[Item, Result](function: Callable[[Item], Result], items: Iterable[Item]) -> Generator[Result]:
    """Apply a function to the items with a few threads and give the results in the order of the items.

    At most ``worker_count() * AHEAD_PER_WORKER`` items are handed out and not taken yet; those not started
    are dropped when the caller stops taking results, and the running ones end before the pool closes. The
    first failure is raised where its result would have been taken.

    Args:
        function: the work on one item; it runs on a thread of the pool.
        items: the items, in order.

    Yields:
        The result for each item, in order.
    """
    workers = worker_count()
    upcoming = iter(items)
    pending: deque[Future[Result]] = deque()
    with ThreadPoolExecutor(workers, thread_name_prefix="archive") as pool:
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
