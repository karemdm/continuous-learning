"""Keep a training within the memory of its device: a cap on CUDA and a batch halved when a step does not fit.

With the WDDM driver (Windows) CUDA does not fail when a process needs more memory than the card has: it
moves the excess to shared system memory and the training goes on many times slower, without an error. ``cap``
limits the caching allocator to the memory free when the training starts, so a step that does not fit raises
``OutOfMemoryError`` on every system. ``Batches`` answers that error by halving the batch for the rest of the
training (an engine that accumulates gradients accumulates twice as many batches, so the images per optimiser
step stay the same), writes a ``batch_reduced`` warning and gives the same images again. A step that does not
fit with one image still fails.

A step can also fit only just: the allocator reaches the cap, frees its whole cache and tries again
(``num_alloc_retries``), many times a step, and the training runs several times slower for many epochs before
a larger image finally raises the error. ``Batches`` halves the batch, keeping the loss of the step, when
``EDGE_STEPS`` steps in a row needed such a retry; one retry alone (the first step after a validation, say) is
the cache making room and changes nothing.

Like every worker module it runs as a script in the ML Python; it imports torch only for a CUDA device.
"""

import gc
import importlib
from collections.abc import Callable, Iterator, Sequence
from typing import Any

MARGIN_BYTES = 256 * 1024 * 1024  # left out of the cap for the CUDA context and the rest of the system
MIN_FRACTION = 0.05
WARNING = "batch_reduced"
EDGE_STEPS = 2  # steps in a row that needed a retry of the allocator before the batch is halved


def is_cuda(device: str) -> bool:
    """Tell whether a device is a CUDA device.

    Args:
        device: ``cpu``, ``mps``, ``cuda`` or ``cuda:N``.

    Returns:
        True for ``cuda`` and ``cuda:N``.
    """
    return device.startswith("cuda")


def cap(device: str) -> float | None:
    """Limit the caching allocator of a CUDA device to the memory free now, less ``MARGIN_BYTES``.

    Call it before the network goes to the device: what the process holds already counts against the cap.

    Args:
        device: ``cpu``, ``mps``, ``cuda`` or ``cuda:N``.

    Returns:
        The fraction of the device memory allowed, or None for a device that is not CUDA.
    """
    if not is_cuda(device):
        return None
    torch = importlib.import_module("torch")
    index = torch.device(device).index
    index = torch.cuda.current_device() if index is None else index
    free, total = torch.cuda.mem_get_info(index)
    fraction = float(min(1.0, max(MIN_FRACTION, (free - MARGIN_BYTES) / total)))
    torch.cuda.set_per_process_memory_fraction(fraction, index)
    return fraction


def is_out_of_memory(error: BaseException) -> bool:
    """Tell whether an error says the device memory ran out.

    Args:
        error: the error of a training step.

    Returns:
        True for ``torch.OutOfMemoryError`` and for an error whose text says "out of memory".
    """
    return type(error).__name__ == "OutOfMemoryError" or "out of memory" in str(error).lower()


def retries(device: str) -> int:
    """Count the allocations that had to free the CUDA cache and try again, since the process started.

    Args:
        device: ``cpu``, ``mps``, ``cuda`` or ``cuda:N``.

    Returns:
        ``num_alloc_retries`` of the device; 0 for a device that is not CUDA.
    """
    if not is_cuda(device):
        return 0
    torch = importlib.import_module("torch")
    index = torch.device(device).index
    index = torch.cuda.current_device() if index is None else index
    return int(torch.cuda.memory_stats(index).get("num_alloc_retries", 0))


def release(device: str) -> None:
    """Give back the memory of a step that failed: collect its tensors and empty the CUDA cache.

    Args:
        device: the device of the training.
    """
    gc.collect()
    if is_cuda(device):
        importlib.import_module("torch").cuda.empty_cache()


class Batches:
    """The batches of a training, halved for the rest of it when a step does not fit the device memory.

    Args:
        size: the images of a batch asked for.
        device: the device of the training.
    """

    def __init__(self, size: int, device: str) -> None:
        self.size = max(1, size)
        self.asked = self.size
        self.device = device
        self.again = False
        self.done = 0
        self.current = 0
        self.count = 0
        self.edge = 0  # the steps in a row that needed a retry of the allocator
        self.kept_epochs = (
            0  # the epochs a training that resumed had done (``_checkpoint.Resumable.restore``)
        )

    def of(self, order: Sequence[Any]) -> Iterator[Sequence[Any]]:
        """Give the rows of each batch of an epoch; after a step that did not fit, the same rows again, fewer.

        Args:
            order: the rows of the epoch, in their order.

        Yields:
            The rows of the next batch.
        """
        self.done, self.count, self.again = 0, len(order), False
        while self.done < len(order):
            rows = order[self.done : self.done + self.size]
            self.current = len(rows)
            yield rows
            if self.again:
                self.again = False
            else:
                self.done += self.current

    def train(self, engine: Any, session: Any, *batch: Any) -> list[float]:
        """Run ``engine.train_step`` on a batch (see ``run``).

        Args:
            engine: the engine; one with ``accumulate`` accumulates twice as many batches after a halving.
            session: the protocol session, for the warning.
            batch: the arguments of the step.

        Returns:
            The loss of the step in a list, or an empty list when it did not fit and the batch was halved.
        """
        return self.run(engine.train_step, session, *batch, engine=engine)

    def run(self, train: Callable[..., float], session: Any, *batch: Any, engine: Any = None) -> list[float]:
        """Run a training step; when it does not fit, halve the batch so its rows come again, fewer at a time.

        When ``EDGE_STEPS`` steps in a row fit only after a retry of the allocator, the batch is halved for
        the next steps and the loss of this one is kept.

        Args:
            train: the step.
            session: the protocol session, for the warning.
            batch: the arguments of the step.
            engine: the engine of the step, when it has one (see ``halve``).

        Returns:
            The loss of the step in a list, or an empty list when it did not fit and the batch was halved.

        Raises:
            RuntimeError: the error of the step when it is not about memory, or when one image does not fit.
            MemoryError: the same, for the memory of the system.
        """
        start = retries(self.device)
        try:
            loss = float(train(*batch))
        except (RuntimeError, MemoryError) as error:
            if self.size == 1 or not is_out_of_memory(error):
                raise
        else:
            self.edge = self.edge + 1 if retries(self.device) > start else 0
            if self.edge >= EDGE_STEPS and self.size > 1:
                self.halve(engine, session, again=False)
            return [loss]
        # outside the except block, so the frames of the failed step and their tensors can be collected
        self.halve(engine, session)
        return []

    def halve(self, engine: Any = None, session: Any = None, again: bool = True) -> None:
        """Halve the batch for the rest of the training and say so.

        Args:
            engine: the engine; its ``accumulate``, when it has one, grows as the batch shrinks.
            session: the protocol session, for the ``batch_reduced`` warning.
            again: the step did not fit, so its rows come again and the half is of the images it really had;
                false after steps that fit only just: the half is of the batch size and nothing comes again.
        """
        release(self.device)
        before = self.size
        base = min(self.size, self.current or self.size) if again else self.size
        self.size = max(1, base // 2)
        self.again = again
        self.edge = 0
        if engine is not None and hasattr(engine, "accumulate"):
            engine.accumulate = max(1, engine.accumulate * before // self.size)
        if session is not None:
            told = "did not fit" if again else "filled"
            message = f"a batch {told} the memory of {self.device}: {self.size} images per batch from now on"
            session.warning(WARNING, message, {"batch_size": self.size, "asked": self.asked})

    def state(self) -> dict[str, int]:
        """Copy what a halving changed, for the checkpoint of an epoch (``_checkpoint``).

        Returns:
            ``{size, edge}``.
        """
        return {"size": self.size, "edge": self.edge}

    def restore(self, state: dict[str, int], session: Any = None) -> None:
        """Put back a copy made with ``state``: a training that resumes keeps the batch it had halved to.

        The warning of the halving went with the worker that stopped, so a smaller batch is said again: the
        card of the version keeps the batch the training ended with.

        Args:
            state: the copy (a missing value keeps the current one).
            session: the protocol session, for the ``batch_reduced`` warning; None says nothing.
        """
        self.size = max(1, min(self.asked, int(state.get("size", self.size))))
        self.edge = int(state.get("edge", self.edge))
        if session is not None and self.size < self.asked:
            message = f"resumed with {self.size} images per batch"
            session.warning(WARNING, message, {"batch_size": self.size, "asked": self.asked})

    def kept(self) -> int:
        """Count the batches of the epochs a training that resumed had already done (``_checkpoint``).

        Returns:
            The batches of ``kept_epochs`` epochs, in batches of the asked size (0 from the start).
        """
        return self.kept_epochs * max(1, -(-self.count // self.asked))

    def progress(self, epoch: int, epochs: int) -> tuple[int, int]:
        """Count the batches done and in all, in batches of the asked size (a halving never moves it back).

        Args:
            epoch: the epoch, from 1.
            epochs: how many at most.

        Returns:
            The batches done, this one included unless it comes again, and the batches in all.
        """
        per_epoch = max(1, -(-self.count // self.asked))
        done = self.done + (0 if self.again else self.current)
        return (epoch - 1) * per_epoch + -(-done // self.asked), epochs * per_epoch
