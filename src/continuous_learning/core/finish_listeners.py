"""Functions told after each job of the queue ends (done, failed or cancelled)."""

import logging
from collections.abc import Callable

LOGGER = logging.getLogger(__name__)


class FinishListeners[Item]:
    """A list of functions called, in order, with the finished job."""

    def __init__(self) -> None:
        self._listeners: list[Callable[[Item], None]] = []

    def add(self, listener: Callable[[Item], None]) -> None:
        """Register a function.

        Args:
            listener: called with each job that ends, on the thread of the lane that ran it (or of the
                caller that cancelled it while it waited), outside the queue lock (the job is no longer
                active, so the function may read the queue).
        """
        self._listeners.append(listener)

    def call(self, item: Item) -> None:
        """Tell every function that a job ended; one that raises is logged and does not stop the others.

        Args:
            item: the finished job.
        """
        for listener in self._listeners:
            try:
                listener(item)
            except Exception:
                LOGGER.exception("a finish listener failed")
