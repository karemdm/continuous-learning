from types import SimpleNamespace

import pytest
from tests.continuous_learning.ml.workers.conftest import OutOfMemoryError

from continuous_learning.ml.workers import _memory
from continuous_learning.ml.workers._memory import (
    EDGE_STEPS,
    MARGIN_BYTES,
    WARNING,
    Batches,
    cap,
    is_out_of_memory,
    retries,
)


class Allocator:
    """Stands for the retry counter of the CUDA caching allocator (``num_alloc_retries``)."""

    def __init__(self) -> None:
        self.retries = 0

    def count(self, device: str) -> int:
        return self.retries


@pytest.fixture(autouse=True)
def allocator(monkeypatch) -> Allocator:
    """No torch in the tests: the retries of the allocator are counted by hand."""
    counter = Allocator()
    monkeypatch.setattr(_memory, "retries", counter.count)
    return counter


class Recorder:
    """A protocol session that keeps the warnings."""

    def __init__(self) -> None:
        self.warnings: list[tuple[str, dict]] = []

    def warning(self, code: str, message: str, params: dict) -> None:
        self.warnings.append((code, params))


class Engine:
    """An engine that accumulates gradients and runs out of memory above ``fits`` images."""

    def __init__(self, fits: int) -> None:
        self.fits = fits
        self.accumulate = 1
        self.sizes: list[int] = []

    def train_step(self, rows: list[int]) -> float:
        self.sizes.append(len(rows))
        if len(rows) > self.fits:
            raise OutOfMemoryError("CUDA out of memory. Tried to allocate 20.00 MiB")
        return float(len(rows))


class FakeCuda:
    """The part of ``torch.cuda`` that ``cap`` uses."""

    def __init__(self, free: int, total: int) -> None:
        self.free, self.total = free, total
        self.fraction: tuple[float, int] | None = None

    def mem_get_info(self, index: int) -> tuple[int, int]:
        return self.free, self.total

    def current_device(self) -> int:
        return 0

    def set_per_process_memory_fraction(self, fraction: float, index: int) -> None:
        self.fraction = (fraction, index)


def epoch(batches: Batches, engine: Engine, session: Recorder, count: int) -> tuple[list[float], list]:
    losses, seen = [], []
    for rows in batches.of(list(range(count))):
        seen.append(list(rows))
        losses.extend(batches.train(engine, session, list(rows)))
    return losses, seen


def test_the_batches_cover_the_epoch_in_order_when_every_step_fits():
    batches, engine = Batches(4, "cuda:0"), Engine(fits=8)
    losses, seen = epoch(batches, engine, Recorder(), 10)
    assert seen == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]] and losses == [4.0, 4.0, 2.0]
    assert batches.size == 4 and engine.accumulate == 1


def test_a_step_that_does_not_fit_comes_again_with_half_the_batch_and_says_so(monkeypatch):
    monkeypatch.setattr(_memory, "release", lambda device: None)
    batches, engine, session = Batches(4, "cuda:0"), Engine(fits=2), Recorder()
    losses, seen = epoch(batches, engine, session, 6)
    assert engine.sizes == [4, 2, 2, 2] and seen == [[0, 1, 2, 3], [0, 1], [2, 3], [4, 5]]
    assert losses == [2.0, 2.0, 2.0] and batches.size == 2
    assert engine.accumulate == 2  # the images per optimiser step stay the same
    assert session.warnings == [(WARNING, {"batch_size": 2, "asked": 4})]
    assert epoch(batches, engine, session, 2)[1] == [[0, 1]]  # the next epochs keep the smaller batch


def test_the_batch_halves_until_it_fits_from_the_images_it_really_had(monkeypatch):
    monkeypatch.setattr(_memory, "release", lambda device: None)
    batches, engine, session = Batches(16, "cuda:0"), Engine(fits=2), Recorder()
    losses, _ = epoch(batches, engine, session, 5)
    assert engine.sizes == [5, 2, 2, 1] and losses == [2.0, 2.0, 1.0]
    assert batches.size == 2 and [params["batch_size"] for _, params in session.warnings] == [2]
    batches, engine, session = Batches(4, "cuda:0"), Engine(fits=1), Recorder()
    epoch(batches, engine, session, 4)
    assert engine.sizes == [4, 2, 1, 1, 1, 1]
    assert [params["batch_size"] for _, params in session.warnings] == [2, 1] and engine.accumulate == 4


def test_a_batch_of_one_that_does_not_fit_still_fails(monkeypatch):
    monkeypatch.setattr(_memory, "release", lambda device: None)
    batches = Batches(2, "cuda:0")
    with pytest.raises(OutOfMemoryError):
        epoch(batches, Engine(fits=0), Recorder(), 4)
    assert batches.size == 1


class Tight:
    """An engine whose steps above ``easy`` images fit only after the allocator freed its cache, retrying."""

    def __init__(self, allocator: Allocator, easy: int) -> None:
        self.allocator, self.easy = allocator, easy
        self.accumulate = 1
        self.sizes: list[int] = []

    def train_step(self, rows: list[int]) -> float:
        self.sizes.append(len(rows))
        if len(rows) > self.easy:
            self.allocator.retries += 25
        return float(len(rows))


def test_steps_that_fit_only_after_retries_of_the_allocator_halve_the_batch_and_keep_their_loss(
    monkeypatch, allocator
):
    monkeypatch.setattr(_memory, "release", lambda device: None)
    batches, session = Batches(4, "cuda:0"), Recorder()
    engine = Tight(allocator, easy=2)
    losses, seen = epoch(batches, engine, session, 16)
    assert EDGE_STEPS == 2
    assert engine.sizes == [4, 4, 2, 2, 2, 2] and losses == [4.0, 4.0, 2.0, 2.0, 2.0, 2.0]
    assert seen[:3] == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]]  # nothing comes again
    assert batches.size == 2 and engine.accumulate == 2
    assert session.warnings == [(WARNING, {"batch_size": 2, "asked": 4})]


def test_one_step_that_needed_a_retry_alone_changes_nothing(allocator):
    batches, session = Batches(4, "cuda:0"), Recorder()
    engine = Engine(fits=8)
    for number, rows in enumerate(batches.of(list(range(16)))):
        if number % 2 == 0:  # every other step, as the first step after a validation can
            allocator.retries += 1
        batches.train(engine, session, list(rows))
    assert engine.sizes == [4, 4, 4, 4] and batches.size == 4 and session.warnings == []


def test_a_batch_of_one_at_the_edge_of_the_memory_goes_on(allocator):
    batches, session = Batches(1, "cuda:0"), Recorder()
    losses, _ = epoch(batches, Tight(allocator, easy=0), session, 4)
    assert losses == [1.0] * 4 and batches.size == 1 and session.warnings == []


def test_the_retries_are_read_on_the_device_and_are_none_elsewhere(monkeypatch):
    monkeypatch.undo()
    stats = {1: {"num_alloc_retries": 7}, 0: {}}
    cuda = SimpleNamespace(memory_stats=lambda index: stats[index], current_device=lambda: 0)
    index_of = {"cuda:1": 1, "cuda": None}
    fake = SimpleNamespace(cuda=cuda, device=lambda name: SimpleNamespace(index=index_of[name]))
    monkeypatch.setattr(_memory.importlib, "import_module", lambda name: fake)
    assert retries("cuda:1") == 7 and retries("cuda") == 0
    assert retries("cpu") == 0 and retries("mps") == 0


def broken(rows: list[int]) -> float:
    raise RuntimeError("size mismatch")


def test_an_error_that_is_not_about_memory_is_not_answered():
    batches, session = Batches(4, "cpu"), Recorder()
    with pytest.raises(RuntimeError, match="size mismatch"):
        batches.run(broken, session, [0, 1])
    assert batches.size == 4 and session.warnings == []


def test_the_progress_counts_batches_of_the_asked_size_and_never_moves_back(monkeypatch):
    monkeypatch.setattr(_memory, "release", lambda device: None)
    batches, engine, session = Batches(4, "cuda:0"), Engine(fits=2), Recorder()
    marks = []
    for rows in batches.of(list(range(8))):
        batches.train(engine, session, list(rows))
        marks.append(batches.progress(2, 3))
    assert marks == [(2, 6), (3, 6), (3, 6), (4, 6), (4, 6)]
    assert [done for done, _ in marks] == sorted(done for done, _ in marks)


def test_the_kept_batches_are_those_of_the_epochs_restored_from_a_checkpoint():
    batches = Batches(4, "cpu")
    next(iter(batches.of(list(range(10)))))  # the epoch has 10 rows
    assert batches.kept() == 0  # a training from the start kept nothing
    batches.kept_epochs = 2
    assert batches.kept() == 6 and batches.kept() <= batches.progress(3, 3)[0]


def test_out_of_memory_is_told_by_the_name_of_the_error_or_its_text():
    assert is_out_of_memory(OutOfMemoryError("x"))
    assert is_out_of_memory(RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB"))
    assert is_out_of_memory(RuntimeError("MPS backend out of memory"))
    assert not is_out_of_memory(RuntimeError("size mismatch"))


def test_the_cap_leaves_other_devices_alone():
    assert cap("cpu") is None and cap("mps") is None


def test_the_cap_allows_the_free_memory_less_a_margin(monkeypatch):
    cuda = FakeCuda(free=5 * 1024**3, total=6 * 1024**3)
    index_of = {"cuda:1": 1, "cuda": None}
    fake = SimpleNamespace(cuda=cuda, device=lambda name: SimpleNamespace(index=index_of[name]))
    monkeypatch.setattr(_memory.importlib, "import_module", lambda name: fake)
    fraction = cap("cuda:1")
    assert fraction == pytest.approx((5 * 1024**3 - MARGIN_BYTES) / (6 * 1024**3))
    assert cuda.fraction == (fraction, 1)
    cap("cuda")
    assert cuda.fraction[1] == 0  # the current device


def test_a_training_that_resumes_keeps_the_batch_it_had_halved_to():
    batches = Batches(8, "cpu")
    batches.size, batches.edge = 2, 1
    again = Batches(8, "cpu")
    again.restore(batches.state())
    assert (again.size, again.edge, again.asked) == (2, 1, 8)
    again.restore({"size": 99})  # never more than asked
    assert again.size == 8 and again.edge == 1


def test_a_training_that_resumes_with_a_halved_batch_says_it_again():
    session = Recorder()
    again = Batches(8, "cpu")
    # the warning of the halving left with the worker that stopped
    again.restore({"size": 2, "edge": 0}, session)
    assert session.warnings == [(WARNING, {"batch_size": 2, "asked": 8})]
    whole = Batches(8, "cpu")
    whole.restore({"size": 8}, session)
    whole.restore({"size": 2})  # no session: nothing to say
    assert len(session.warnings) == 1
