"""The checkpoint of a fine-tuning; the round trip needs PyTorch (marked ``ml``)."""

import io
from types import SimpleNamespace

import numpy as np
import pytest

from continuous_learning.ml.workers._checkpoint import (
    FILE,
    FOLDER,
    SAVE_EVERY,
    Resumable,
    engine_parts,
    restore_steps,
    save_steps,
)
from continuous_learning.ml.workers._memory import Batches
from continuous_learning.ml.workers._protocol import Session


def test_a_training_without_pytorch_parts_writes_nothing_and_starts_at_the_first_epoch(tmp_path):
    fake = SimpleNamespace(weights=[1.0], state=dict, load_state=lambda state: None)  # the NumPy engine
    resumable = Resumable(tmp_path, engine=fake)
    assert engine_parts(fake) == {} and not resumable.active
    resumable.save(1, [{"epoch": 1}], (0.5, 1, {}), over=False)
    assert not (tmp_path / FOLDER).exists()
    assert resumable.restore(Session("j1", io.StringIO()))["epoch"] == 0


def test_the_seconds_of_a_training_that_goes_on_add_those_before_the_stop(tmp_path, monkeypatch):
    clock = iter([100.0, 107.5])
    monkeypatch.setattr("continuous_learning.ml.workers._checkpoint.time.monotonic", lambda: next(clock))
    resumable = Resumable(tmp_path)
    resumable.carried = 12.5  # what the checkpoint of the stopped run held
    assert resumable.seconds() == 20.0  # the whole training, as an uninterrupted run reports it


def network():
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    model = torch.nn.Linear(3, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=4)
    return torch, model, optimizer, schedule


def step(torch, model, optimizer, schedule):
    optimizer.zero_grad()
    model(torch.ones(4, 3)).pow(2).sum().backward()
    optimizer.step()
    schedule.step()


@pytest.mark.ml
def test_the_state_of_an_epoch_comes_back_whole_and_goes_on_as_in_one_run(tmp_path):
    torch, model, optimizer, schedule = network()
    batches = Batches(8, "cpu")
    batches.size = 4  # halved during the first epoch
    step(torch, model, optimizer, schedule)
    parts = {"model": model, "optimizer": optimizer, "schedule": schedule}
    best = (0.75, 1, {name: value.clone() for name, value in model.state_dict().items()})
    first = Resumable(tmp_path, parts, batches=batches)
    first.carried = 3.0  # this run itself went on from an earlier stop
    first.save(1, [{"epoch": 1, "loss": 0.5}], best, over=False, rng={"a": 2**70})
    assert sorted(path.name for path in (tmp_path / FOLDER).iterdir()) == [FILE]  # no part file left
    expected = torch.rand(2)  # the generator went on after the save
    step(torch, model, optimizer, schedule)
    one_go = model.weight.detach().clone()

    torch, model, optimizer, schedule = network()  # the job made again builds the same training
    again = Batches(8, "cpu")
    resumable = Resumable(
        tmp_path, {"model": model, "optimizer": optimizer, "schedule": schedule}, batches=again
    )
    out = io.StringIO()
    saved = resumable.restore(Session("j1", out))
    assert '"code":"batch_reduced"' in out.getvalue()  # the halved batch is said again for the card
    assert (saved["epoch"], saved["over"], saved["history"], again.size) == (
        1,
        False,
        [{"epoch": 1, "loss": 0.5}],
        4,
    )
    assert saved["best"][:2] == (0.75, 1) and saved["extra"] == {"rng": {"a": 2**70}}
    assert again.kept_epochs == 1  # the progress says the first epoch was already done
    assert torch.equal(torch.rand(2), expected)
    assert 3.0 <= resumable.carried <= resumable.seconds()  # the time before the stop stays
    step(torch, model, optimizer, schedule)
    assert torch.allclose(model.weight, one_go)  # optimiser and schedule went on, not started again
    resumable.clear()
    assert not (tmp_path / FOLDER).exists()


@pytest.mark.ml
def test_a_checkpoint_that_cannot_be_read_starts_the_training_again(tmp_path):
    torch, model, optimizer, schedule = network()
    (tmp_path / FOLDER).mkdir()
    (tmp_path / FOLDER / FILE).write_bytes(b"cut")
    out = io.StringIO()
    saved = Resumable(tmp_path, {"model": model}).restore(Session("j1", out))
    assert saved["epoch"] == 0 and "starts again" in out.getvalue()


@pytest.mark.ml
def test_a_training_whose_examples_changed_before_it_resumed_starts_again(tmp_path):
    torch, model, optimizer, schedule = network()
    view = tmp_path / "dataset.jsonl"
    view.write_text('{"image_id": "a"}\n', encoding="utf-8")
    inputs = {"dataset": str(view), "classes": ["c001"]}
    Resumable(tmp_path, {"model": model}, inputs=inputs).save(1, [], None, over=False)
    assert (
        Resumable(tmp_path, {"model": model}, inputs=inputs).restore(Session("j1", io.StringIO()))["epoch"]
        == 1
    )
    view.write_text('{"image_id": "a"}\n{"image_id": "b"}\n', encoding="utf-8")  # a person labelled one more
    out = io.StringIO()
    assert Resumable(tmp_path, {"model": model}, inputs=inputs).restore(Session("j1", out))["epoch"] == 0
    assert "examples changed" in out.getvalue()


@pytest.mark.ml
def test_a_training_counted_in_steps_saves_every_few_steps_and_when_stopped_then_goes_on_from_there(tmp_path):
    torch, model, optimizer, schedule = network()
    parts = {"model": model, "optimiser": optimizer, "schedule": schedule}
    resumable, generator = Resumable(tmp_path, parts, unit="step"), np.random.default_rng(0)
    for done in (0, 3, SAVE_EVERY * 3):  # nothing done yet, between two saves, every step done
        save_steps(resumable, done, SAVE_EVERY * 3, generator)
    assert not (tmp_path / FOLDER).exists()
    generator.integers(10, size=5)
    save_steps(resumable, 3, SAVE_EVERY * 3, generator, stopped=True)  # the app closed after step 3
    expected = generator.integers(1000, size=4)
    again, out = np.random.default_rng(0), io.StringIO()
    assert restore_steps(Resumable(tmp_path, parts, unit="step"), Session("j1", out), again) == 3
    assert again.integers(1000, size=4).tolist() == expected.tolist()  # the same images are picked next
    assert "resumed after step 3" in out.getvalue()
