"""Workers import their neighbours as top-level modules (``import _common``), because they run as scripts.

A test that imports a worker module as part of the package has no such path, so ``_common``, ``_gfsam``,
``_matching_nested``, ``_sam_predict`` and ``_spm`` are loaded once here with the workers folder on the path,
and stay in ``sys.modules`` for the workers that ask for them. ``bpe_model`` writes a tiny SentencePiece BPE
model (the format of the tokenizer of TIPS). ``deimv2_code`` gives the ``code`` of a DEIMv2 detector block:
the model code is downloaded on demand, so the tests that build the real network read it from
``CL_DEIMV2_CODE`` (a folder the app downloaded) or skip.
"""

import importlib.util
import io
import json
import os
import struct
import subprocess
import sys
from functools import cache, partial
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from continuous_learning.ml.catalog.components import Components
from continuous_learning.ml.core.runner import RUN_SCRIPT
from continuous_learning.ml.workers import _protocol

WORKERS = str(Path(RUN_SCRIPT).parent)

sys.path.insert(0, WORKERS)
try:
    import _common  # noqa: F401
    import _gfsam  # noqa: F401
    import _matching_nested  # noqa: F401
    import _sam_predict  # noqa: F401
    import _spm  # noqa: F401
finally:
    sys.path.remove(WORKERS)


def load_worker(name: str):
    """Import the worker (or helper module) ``name`` the way run.py does: its neighbours are on the path."""
    sys.path.insert(0, WORKERS)
    try:
        spec = importlib.util.spec_from_file_location(f"{name}_under_test", Path(WORKERS) / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(WORKERS)
    return module


def ml_python() -> str:
    return os.environ.get("CONTINUOUS_LEARNING_ML_PYTHON") or sys.executable


@cache
def has_modules(python: str, modules: str) -> bool:
    """Whether ``python`` can ``import <modules>`` (a comma separated list)."""
    try:
        found = subprocess.run(
            [python, "-c", f"import {modules}"], capture_output=True, timeout=300, check=False
        )
    except OSError:
        return False
    return found.returncode == 0


def has_torch(python: str) -> bool:
    return has_modules(python, "torch, timm")


@pytest.fixture
def python():
    found = ml_python()
    if not has_torch(found):
        pytest.skip("the ML Python has no torch or timm")
    return found


def images(folder, count, start=0, group=None):
    """``count`` random 40 x 40 PNGs in ``folder``, as the image items of a worker spec."""
    items = []
    for number in range(start, start + count):
        pixels = np.random.default_rng(number).integers(0, 255, (40, 40, 3), dtype=np.uint8)
        path = folder / f"i{number}.png"
        Image.fromarray(pixels).save(path)
        items.append({"id": f"i{number}", "path": str(path), "group": group or f"g{number}"})
    return items


def cancel(session: _protocol.Session) -> None:
    """Mark a session as cancelled, as its cancel file does when the server writes it."""
    session._cancel.set()


def progress_then_stop(live, step, phase, done, total, unit=None, kept=0):
    """Report the progress, then ask the training to stop once it did ``step`` steps (as the app does)."""
    _protocol.Session.progress(live, phase, done, total, unit, kept)
    if phase == "train" and done == step:
        cancel(live)


def fit_in_process(worker, folder, items, data, step=0):
    """Run ``fit`` of ``worker`` on ``data``, its output in ``folder``, stopped after ``step`` steps if any.

    Returns:
        The result, the bank it wrote and the protocol lines it printed.
    """
    out = io.StringIO()
    live = _protocol.Session("j1", out)
    if step:
        live.progress = partial(progress_then_stop, live, step)
    result = worker.Family({**data, "inputs": {"images": items}, "out_dir": str(folder / "out")}).fit(live)
    lines = [json.loads(line) for line in out.getvalue().splitlines()]
    return result, dict(np.load(folder / "out" / "bank.npz")), lines


def run(python, folder, data):
    """Run ``run.py`` on the spec ``data`` in ``folder``: the exit code and the lines it printed."""
    path = folder / f"{data['op']}.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    done = subprocess.run(
        [python, "-u", str(RUN_SCRIPT), str(path)], cwd=folder, capture_output=True, text=True, timeout=900
    )
    lines = [json.loads(line) for line in done.stdout.splitlines() if line.strip()]
    return done.returncode, lines


# (piece, score, type): control 3, unknown 2, normal 1, byte 6; "▁" is the space of SentencePiece
PIECES = [
    ("<pad>", 0.0, 3),
    ("</s>", 0.0, 3),
    ("<unk>", 0.0, 2),
    ("<0xC3>", 0.0, 6),
    ("<0xA9>", 0.0, 6),
    ("\u2581", -1.0, 1),
    ("a", -2.0, 1),
    ("b", -2.0, 1),
    ("c", -2.0, 1),
    ("ab", -3.0, 1),
    ("\u2581a", -4.0, 1),
    ("\u2581ab", -5.0, 1),
    ("bc", -6.0, 1),
]


def varint(value: int) -> bytes:
    out = bytearray()
    while True:
        byte, value = value & 0x7F, value >> 7
        out.append(byte | (0x80 if value else 0))
        if not value:
            return bytes(out)


def field_bytes(number: int, payload: bytes) -> bytes:
    return varint(number << 3 | 2) + varint(len(payload)) + payload


def field_int(number: int, value: int) -> bytes:
    return varint(number << 3) + varint(value)


def piece_message(piece: str, score: float, kind: int) -> bytes:
    score_field = varint(2 << 3 | 5) + struct.pack("<f", score)
    return field_bytes(1, piece.encode("utf-8")) + score_field + field_int(3, kind)


def write_bpe_model(path: Path, model_type: int = 2) -> Path:
    """Write a SentencePiece model with the pieces of ``PIECES`` (``model_type`` 2 is BPE, 1 unigram)."""
    data = b"".join(field_bytes(1, piece_message(*piece)) for piece in PIECES)
    data += field_bytes(2, field_bytes(1, b"tests") + field_int(3, model_type))
    data += field_bytes(3, field_bytes(1, b"nmt_nfkc") + field_int(3, 1))
    path.write_bytes(data)
    return path


@pytest.fixture
def deimv2_code() -> dict:
    """The ``code`` of the DEIMv2 detector block from ``CL_DEIMV2_CODE``; skips when it is not downloaded."""
    folder = os.environ.get("CL_DEIMV2_CODE", "")
    code = Components().get("deimv2").code
    if not folder or code is None or not all((Path(folder) / item.path).is_file() for item in code.files):
        pytest.skip("the model code of DEIMv2 is not downloaded (CL_DEIMV2_CODE)")
    return {"root": folder, "files": code.hashes()}


@pytest.fixture
def bpe_model(tmp_path):
    return write_bpe_model(tmp_path / "tokenizer.model")


@pytest.fixture
def unigram_model(tmp_path):
    return write_bpe_model(tmp_path / "unigram.model", model_type=1)


class AnomalyChecks:
    """The checks the anomaly workers repeat, run through the ``run`` and ``spec`` of one test file."""

    def __init__(self, python, folder: Path, run, spec) -> None:
        self.python = python
        self.folder = folder
        self.run = run
        self.spec = spec

    def self_check(self, checks: list[str] | None = None) -> None:
        """The self check ends well; with ``checks`` it also names the checks it ran, in order."""
        code, lines = self.run(self.python, self.folder, self.spec("self_check", {}))
        assert code == 0, lines
        result = lines[-1]["result"]
        assert result["ok"] is True
        if checks is not None:
            assert result["checks"] == checks

    def unreadable_fit_fails(self) -> None:
        """A fit whose only image cannot be read ends with an error line and a non-zero code."""
        missing = {"images": [{"id": "x", "path": str(self.folder / "no.png")}]}
        code, lines = self.run(self.python, self.folder, self.spec("fit", missing))
        assert code != 0
        assert lines[-1]["type"] == "error"

    def empty_predict(self, fit_inputs: dict, features: int, **fit_options) -> None:
        """Predicting no image writes empty results of ``features`` columns after a fit of ``fit_inputs``."""
        code, _ = self.run(self.python, self.folder, self.spec("fit", fit_inputs, **fit_options))
        assert code == 0
        predict_dir = self.folder / "predict"
        predict_dir.mkdir()
        inputs = {"images": [], "bank": str(self.folder / "out" / "bank.npz")}
        code, lines = self.run(self.python, predict_dir, self.spec("predict", inputs))
        assert code == 0, lines
        assert lines[-1]["result"]["scored"] == 0
        assert np.load(predict_dir / "out" / "vectors.npy").shape == (0, features)
        assert np.load(predict_dir / "out" / "image_scores.npy").shape == (0,)
        assert json.loads((predict_dir / "out" / "ids.json").read_text()) == []

    def predict_resumes(self, fit_inputs: dict, kept: str = "scored", **fit_options) -> None:
        """A predict that runs again after a stop measures only the images an earlier attempt left.

        ``kept`` is the folder of one file per image measured; other settings keep nothing.
        """
        assert self.run(self.python, self.folder, self.spec("fit", fit_inputs, **fit_options))[0] == 0
        inputs = {"images": images(self.folder, 3, start=10), "bank": str(self.folder / "out" / "bank.npz")}
        asked = self.spec("predict", inputs)
        predict_dir = self.folder / "predict"
        predict_dir.mkdir()
        assert self.run(self.python, predict_dir, asked)[0] == 0
        first = np.load(predict_dir / "out" / "image_scores.npy")
        (predict_dir / "out" / kept / "i11.npz").unlink()  # the image a stop left unmeasured
        code, lines = self.run(self.python, predict_dir, asked)
        assert code == 0, lines
        steps = [line for line in lines if line["type"] == "progress" and line["phase"] == "score"]
        assert (steps[0]["done"], steps[0]["kept"]) == (2, 2)
        assert (steps[-1]["done"], steps[-1]["total"]) == (3, 3)
        assert lines[-1]["result"]["scored"] == 3
        assert np.allclose(np.load(predict_dir / "out" / "image_scores.npy"), first, atol=1e-4)
        asked["seed"] = 1  # other settings: nothing kept
        code, lines = self.run(self.python, predict_dir, asked)
        steps = [line for line in lines if line["type"] == "progress" and line["phase"] == "score"]
        assert steps[0].get("kept", 0) == 0

    def fit_resumes(self, kept_bank: bool = True, **fit_options) -> None:
        """A fit that runs again after a stop scores only the Normal images an earlier attempt left.

        With ``kept_bank`` the bank of the earlier attempt is not written again either.
        """
        asked = self.spec("fit", {"images": images(self.folder, 3)}, **fit_options)
        assert self.run(self.python, self.folder, asked)[0] == 0
        out = self.folder / "out"
        first = np.load(out / "normal_scores.npy")
        written = (out / "bank.npz").stat().st_mtime_ns
        (out / "normal_scored" / "i1.npz").unlink()  # the image a stop left unscored
        code, lines = self.run(self.python, self.folder, asked)
        assert code == 0, lines
        steps = [line for line in lines if line["type"] == "progress" and line["phase"] == "normal_scores"]
        assert (steps[0]["done"], steps[0]["kept"]) == (2, 2)
        assert (steps[-1]["done"], steps[-1]["total"]) == (3, 3)
        assert np.allclose(np.load(out / "normal_scores.npy"), first, atol=1e-5)
        assert ((out / "bank.npz").stat().st_mtime_ns == written) is kept_bank
        asked["seed"] = 1  # other settings: nothing kept
        code, lines = self.run(self.python, self.folder, asked)
        steps = [line for line in lines if line["type"] == "progress" and line["phase"] == "normal_scores"]
        assert steps[0].get("kept", 0) == 0


@pytest.fixture
def anomaly_checks(python, tmp_path):
    """``anomaly_checks(run, spec)``: the shared checks of an anomaly worker, in this test's folder."""

    def make(run, spec) -> AnomalyChecks:
        return AnomalyChecks(python, tmp_path, run, spec)

    return make


class FinetuneChecks:
    """The fine-tuning tests the four workers repeat, on one file's ``worker``, ``spec_of``, ``session``."""

    def __init__(self, worker, spec_of, session, folder: Path) -> None:
        self.worker = worker
        self.spec_of = spec_of
        self.session = session
        self.folder = folder

    def without_validation_keeps_the_last_epoch(self) -> None:
        spec = self.spec_of(self.folder)
        del spec["inputs"]["validation_dataset"]
        result = self.worker.Family(spec).fit(self.session()[0])
        assert result["trained"] is True and result["best_epoch"] == 3

    def patience_stops_without_improvement(self) -> None:
        result = self.worker.Family(self.spec_of(self.folder, epochs=10, patience=1)).fit(self.session()[0])
        assert result["epochs_run"] < 10

    def a_tie_goes_to_the_epoch_the_tie_breaker_prefers(self, monkeypatch, patches) -> None:
        """The measure stays the same and the tie-breaker rises: the last epoch is kept, no early stop.

        Args:
            monkeypatch: the fixture.
            patches: ``(owner, name, replacement)`` that fix the measure and make the tie-breaker rise.
        """
        for owner, name, replacement in patches:
            monkeypatch.setattr(owner, name, replacement)
        result = self.worker.Family(self.spec_of(self.folder, epochs=6, patience=2)).fit(self.session()[0])
        assert result["epochs_run"] == 6 and result["best_epoch"] == 6

    def unreadable_image_is_warned_and_skipped(self, delete_files: bool = False) -> None:
        """One training image is unreadable: a deleted file (and a prediction one), or a wrong path."""
        spec = self.spec_of(self.folder)
        path = Path(spec["inputs"]["dataset"])
        lines = [json.loads(text) for text in path.read_text(encoding="utf-8").splitlines()]
        if delete_files:
            Path(spec["inputs"]["predict"][0]["path"]).unlink()
            Path(lines[0]["path"]).unlink()
        else:
            lines[0]["path"] = str(self.folder / "gone.png")
            path.write_text("\n".join(json.dumps(line) for line in lines), encoding="utf-8")
        live, out = self.session()
        assert self.worker.Family(spec).fit(live)["trained"] is True
        assert out.getvalue().count('"bad_image"') >= (2 if delete_files else 1)

    def warm_start_begins_from_the_earlier_version(self, weights: str) -> None:
        """A second fit starts from the weights of a first; ``weights`` names the engine array to compare."""
        self.worker.Family(self.spec_of(self.folder / "a")).fit(self.session()[0])
        earlier = self.folder / "a" / "out" / "weights" / "model.npz"
        spec = self.spec_of(self.folder / "b", epochs=1)
        spec["inputs"]["start_weights"] = str(earlier)
        family = self.worker.Family(spec)
        family.engine.build(family.classes, pretrained=True, start=earlier)
        with np.load(earlier) as stored:
            assert np.allclose(getattr(family.engine, weights), stored[weights])
        assert family.fit(self.session()[0])["trained"] is True

    def warm_start_is_skipped_for_other_classes_or_lost_weights(self) -> None:
        self.worker.Family(self.spec_of(self.folder / "one")).fit(self.session()[0])
        second = self.spec_of(self.folder / "two")
        second["inputs"]["start_weights"] = str(self.folder / "one" / "out" / "weights" / "model.npz")
        live, out = self.session()
        assert self.worker.Family(second).fit(live)["trained"] is True
        assert "warm_start_skipped" not in out.getvalue()
        second["inputs"]["classes"] = ["c001"]
        live, out = self.session()
        self.worker.Family(second).fit(live)
        assert "warm_start_skipped" in out.getvalue()
        second["inputs"]["start_weights"] = str(self.folder / "nowhere" / "model.npz")
        live, out = self.session()
        self.worker.Family(second).fit(live)
        assert "unreadable" in out.getvalue()


def rising():
    """Give a function that answers 0.1, 0.2... on each call, whatever the arguments."""
    calls = iter(range(1, 1000))
    return lambda *args, **kwargs: next(calls) / 10


@pytest.fixture
def finetune_checks(tmp_path):
    """``finetune_checks(worker, spec_of, session)``: the shared fine-tuning checks, in this test's folder."""

    def make(worker, spec_of, session) -> FinetuneChecks:
        return FinetuneChecks(worker, spec_of, session, tmp_path)

    return make


def tokens_of(labels: np.ndarray) -> np.ndarray:
    """Patch tokens that are one direction per label, with a little seeded noise."""
    noise = np.random.default_rng(0).normal(0, 0.01, (*labels.shape, 4))
    return (np.eye(4)[labels] + noise).astype(np.float32)


def square_labels(side: int, x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
    labels = np.zeros((side, side), dtype=np.int64)
    labels[y0:y1, x0:x1] = 1
    return labels


class OutOfMemoryError(RuntimeError):
    """Stands for ``torch.OutOfMemoryError``, what a CUDA step that does not fit raises."""


class Session:
    def __init__(self):
        self.seen = []

    def progress(self, phase, done, total):
        self.seen.append((phase, done, total))


def only_the_first_image_shows_b(view):
    """Give the class b to the first image only, and let the levels count the first and the last."""
    lines = [json.loads(text) for text in view.read_text(encoding="utf-8").splitlines()]
    lines[0]["objects"][0]["class"] = "b"
    lines[1]["complete"] = False
    lines[2].update(complete=False, absent=["b"])
    view.write_text("\n".join(json.dumps(line) for line in lines), encoding="utf-8")


def coloured(path: Path, colour: tuple[int, int, int], square: tuple[int, int, int, int]) -> dict:
    """A grey picture with a square of a colour, as ``{id, path}``."""
    pixels = np.full((48, 64, 3), 128, dtype=np.uint8)
    x0, y0, x1, y1 = square
    pixels[y0:y1, x0:x1] = colour
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixels).save(path)
    return {"id": path.stem.rjust(16, "0"), "path": str(path)}


def mask_dataset(tmp_path, count=3):
    lines = []
    for number in range(count):
        pixels = np.random.default_rng(number).integers(0, 255, (28, 42, 3), dtype=np.uint8)
        path = tmp_path / f"i{number}.png"
        Image.fromarray(pixels).save(path)
        grid = np.zeros((28, 42), dtype=bool)
        grid[:, number * 7 : number * 7 + 14] = True
        Image.fromarray(grid).save(tmp_path / f"m{number}.png")
        lines.append(
            {
                "image_id": f"i{number}",
                "path": str(path),
                "w": 42,
                "h": 28,
                "objects": [{"kind": "mask", "class": "a", "png": str(tmp_path / f"m{number}.png")}],
                "absent": [],
                "complete": True,
            }
        )
    view = tmp_path / "dataset.jsonl"
    view.write_text("\n".join(json.dumps(line) for line in lines), encoding="utf-8")
    return view, [{"id": line["image_id"], "path": line["path"]} for line in lines]
