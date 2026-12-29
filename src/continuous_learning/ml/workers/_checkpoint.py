"""The checkpoint of a fine-tuning: the state at the end of its last epoch, so a job that resumes goes on.

A job that the app stopped goes back to the queue at the next start and keeps its run folder
(docs/ARCHITECTURE.md 5.1). At the end of every epoch the training writes ``<out_dir>/checkpoint/last.pt``
whole or not at all (a ``.part`` file renamed into place, so only the last complete epoch is ever there):
the weights, the optimiser, the learning rate schedule, the epoch, the batch size (halved or not, see
``_memory.Batches``), the early stop (the best value, its epoch and its weights, and whether the training
was over) and the states of the random generators. The training made again reads it and goes on from the
next epoch, with the same total of epochs; it removes it once its weights are written.

The parts are what the training has: a network, an optimiser and a schedule, by name (``Resumable``), or an
engine (``engine_parts``: its network through ``state`` and ``load_state``, its ``optimizer`` or
``optimiser``, its ``schedule`` and how many batches it accumulates). A training without PyTorch parts (the
fake engine, NumPy only) writes no checkpoint and starts again, as does one whose checkpoint cannot be read.
A training counted in steps instead of epochs (EfficientAD, Dinomaly) keeps the same file every
``SAVE_EVERY`` steps and when it is stopped (``restore_steps`` and ``save_steps``), with the state of its
NumPy generator, and goes on from the step after it.
The file is read with ``weights_only``: tensors, numbers, strings, lists and dicts only. It names the
examples it learned from (``fingerprint``): when they changed before the job resumed, the training starts
again.
"""

import hashlib
import importlib
import importlib.util
import json
import os
import pickle
import shutil
import time
from pathlib import Path
from typing import Any

FOLDER = "checkpoint"
FILE = "last.pt"
PART = ".part"
PARTS = ("optimizer", "optimiser", "schedule")  # what an engine may hold besides its network
COUNTS = ("accumulate", "accumulated")  # the batches an engine accumulates, and those it has seen
SAVE_EVERY = 100  # steps between two checkpoints of a training counted in steps
GENERATOR = "generator"  # the state of the NumPy generator of a training counted in steps


def has_torch() -> bool:
    """Tell whether PyTorch can be imported.

    Returns:
        True when it is installed.
    """
    return importlib.util.find_spec("torch") is not None


def rng_state(device: str) -> dict[str, Any]:
    """Copy the states of the random generators of PyTorch (and of the GPU of the training).

    Args:
        device: the device of the training.

    Returns:
        ``{cpu, cuda}``; ``cuda`` is None off CUDA.
    """
    torch = importlib.import_module("torch")
    cuda = torch.cuda.get_rng_state_all() if device.startswith("cuda") and torch.cuda.is_available() else None
    return {"cpu": torch.get_rng_state(), "cuda": cuda}


def set_rng_state(state: dict[str, Any]) -> None:
    """Put back the states copied with ``rng_state``.

    Args:
        state: the copy.
    """
    torch = importlib.import_module("torch")
    torch.set_rng_state(state["cpu"])
    if state.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def fingerprint(inputs: dict[str, Any]) -> str:
    """Name the examples of a training: its inputs and the content of the dataset views they point to.

    Args:
        inputs: the ``inputs`` of the spec.

    Returns:
        A SHA-256 in hex; the same examples give the same one.
    """
    digest = hashlib.sha256(json.dumps(inputs, sort_keys=True, default=str).encode("utf-8"))
    for name in ("dataset", "validation_dataset"):
        path = inputs.get(name)
        if isinstance(path, str) and os.path.isfile(path):
            digest.update(Path(path).read_bytes())
    return digest.hexdigest()


def engine_parts(engine: Any) -> dict[str, Any]:
    """Give the parts of an engine that a checkpoint keeps besides its network.

    Args:
        engine: the engine of a training.

    Returns:
        Name to its optimiser and schedule (each with ``state_dict``); empty for an engine without them.
    """
    return {
        name: getattr(engine, name) for name in PARTS if hasattr(getattr(engine, name, None), "state_dict")
    }


class Resumable:
    """Write the checkpoint of a training at the end of each epoch and read it back when it resumes.

    Args:
        out_dir: the output folder of the worker (the checkpoint goes in ``checkpoint/``).
        parts: name to what has a ``state_dict`` (a network, an optimiser, a schedule).
        engine: the engine of the training, or None; its network, optimiser, schedule and counts are kept.
        batches: the batches of the training (``_memory.Batches``), or None.
        device: the device of the training, when there are no batches to tell it.
        inputs: the ``inputs`` of the spec (``fingerprint``).
        unit: what the saved count counts (``epoch``, or ``step``), for the log.
    """

    def __init__(
        self,
        out_dir: Path,
        parts: dict[str, Any] | None = None,
        engine: Any = None,
        batches: Any = None,
        device: str = "cpu",
        inputs: dict[str, Any] | None = None,
        unit: str = "epoch",
    ) -> None:
        self.path = out_dir / FOLDER / FILE
        self.key = fingerprint(inputs or {})
        self.engine = engine
        self.parts = {**(parts or {}), **({} if engine is None else engine_parts(engine))}
        self.batches = batches
        self.device = str(getattr(batches, "device", device))  # the batches know the device of the training
        self.active = bool(self.parts) and has_torch()  # nothing to keep without PyTorch parts
        self.unit = unit  # what the saved count counts, for the log
        self.carried = 0.0  # seconds of training before the stop this run goes on from (read by ``restore``)
        self._began = time.monotonic()

    def seconds(self) -> float:
        """Give the seconds of training so far, those before a stop included.

        Returns:
            The seconds the checkpoint carried plus those since this object was made.
        """
        return self.carried + time.monotonic() - self._began

    def save(
        self, epoch: int, history: list[Any], best: tuple[float, int, Any] | None, over: bool, **extra: Any
    ) -> None:
        """Write the state at the end of an epoch, whole or not at all.

        Args:
            epoch: the epoch that ended, from 1.
            history: the metrics of every epoch so far.
            best: the best value, its epoch and its weights, or None.
            over: the training ends after this epoch (the last one, or an early stop).
            **extra: more values to keep (the state of a NumPy generator...).
        """
        if not self.active:
            return
        torch = importlib.import_module("torch")
        state: dict[str, Any] = {
            "key": self.key,
            "epoch": epoch,
            "over": over,
            "history": history,
            "seconds": self.seconds(),
            "best": None if best is None else [float(best[0]), int(best[1])],
            "best_state": None if best is None else best[2],
            "parts": {name: part.state_dict() for name, part in self.parts.items()},
            "rng": rng_state(self.device),
            "extra": extra,
        }
        if self.engine is not None:
            state["network"] = self.engine.state()
            state["counts"] = {
                name: int(getattr(self.engine, name)) for name in COUNTS if hasattr(self.engine, name)
            }
        if self.batches is not None:
            state["batches"] = self.batches.state()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp = self.path.with_name(FILE + PART)
        torch.save(state, str(temp))
        os.replace(temp, self.path)

    def restore(self, session: Any) -> dict[str, Any]:
        """Read the checkpoint and put the training back as it was at the end of that epoch.

        Args:
            session: the protocol session, for the log (and the ``batch_reduced`` warning of a batch halved
                before the stop, ``_memory.Batches.restore``).

        Returns:
            The state: ``epoch`` (the last one done, 0 when there is nothing to resume from), ``over``,
            ``history``, ``best`` as ``(value, epoch, weights)`` or None, and ``extra``.
        """
        fresh: dict[str, Any] = {"epoch": 0, "over": False, "history": [], "best": None, "extra": {}}
        if not self.active or not self.path.is_file():
            return fresh
        torch = importlib.import_module("torch")
        try:
            state: dict[str, Any] = torch.load(str(self.path), map_location="cpu", weights_only=True)
        except (
            OSError,
            RuntimeError,
            EOFError,
            ValueError,
            pickle.UnpicklingError,
        ) as error:  # cut: nothing changed
            session.log(
                f"the checkpoint could not be read ({type(error).__name__}): the training starts again"
            )
            return fresh
        if state.get("key") != self.key:
            session.log("the examples changed since the checkpoint: the training starts again")
            return fresh
        for name, part in self.parts.items():  # the same job builds the same network: a mismatch is a bug
            part.load_state_dict(state["parts"][name])
        if self.engine is not None:
            self.engine.load_state(state["network"])
            for name, value in state.get("counts", {}).items():
                setattr(self.engine, name, int(value))
        if self.batches is not None:
            self.batches.restore(state.get("batches") or {}, session)
            self.batches.kept_epochs = int(state["epoch"])  # its progress says these were already done
        set_rng_state(state["rng"])
        self.carried = float(state.get("seconds", 0.0))
        best = state.get("best")
        state["best"] = None if best is None else (float(best[0]), int(best[1]), state.get("best_state"))
        session.log(f"resumed after {self.unit} {state['epoch']}")
        return state

    def clear(self) -> None:
        """Remove the checkpoint: the training is over and its weights are written."""
        shutil.rmtree(self.path.parent, ignore_errors=True)


def restore_steps(resumable: Resumable, session: Any, generator: Any) -> int:
    """Put a training counted in steps back where its checkpoint left it.

    Args:
        resumable: the checkpoint of the training (``unit="step"``).
        session: the protocol session, for the log.
        generator: the NumPy generator that picks the images of each step; its state comes back too.

    Returns:
        The steps already done: 0 when there is nothing to go on from.
    """
    saved = resumable.restore(session)
    done = int(saved["epoch"])
    if done and GENERATOR in saved["extra"]:
        generator.bit_generator.state = saved["extra"][GENERATOR]
    return done


def save_steps(resumable: Resumable, done: int, steps: int, generator: Any, stopped: bool = False) -> None:
    """Write the checkpoint of a training counted in steps every ``SAVE_EVERY`` steps and when it stops.

    Args:
        resumable: the checkpoint of the training.
        done: the steps done so far.
        steps: how many in all.
        generator: the NumPy generator that picks the images of each step.
        stopped: the training was asked to stop before its last step (the next start goes on from here).
    """
    if done and (stopped or done % SAVE_EVERY == 0) and done < steps:
        resumable.save(done, [], None, over=False, **{GENERATOR: generator.bit_generator.state})
