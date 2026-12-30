"""The worker of ``ano-winclip``.

Most tests run ``Family`` in this process with a stand-in for ``open_clip`` (a tiny ViT with the attributes
the worker reads), so they need torch but not open_clip. The ones marked ``slow`` run it end to end through
``run.py`` with OpenCLIP ViT-B/16 and random weights (nothing is downloaded): skipped when the ML Python lacks
torch or open_clip. Marked ``ml``: skipped when the ML Python lacks torch.
"""

import io
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from tests.continuous_learning.ml.workers.conftest import (
    fit_in_process,
    has_modules,
    images,
    load_worker,
    ml_python,
    run,
)

from continuous_learning.ml.core.runner import RUN_SCRIPT
from continuous_learning.ml.workers import _protocol

torch = pytest.importorskip("torch")
safetensors_torch = pytest.importorskip("safetensors.torch")

WORKER = Path(RUN_SCRIPT).parent / "winclip.py"
pytestmark = pytest.mark.ml
slow = pytest.mark.slow
WIDTH = 8  # the width of the stand-in tower; its image embedding has the 512 of ViT-B/16


class FakeVisual(torch.nn.Module):
    """The image tower of ViT-B/16 at 224 (14 x 14 patches of 16 px), with the attributes the worker reads."""

    def __init__(self):
        super().__init__()
        self.conv1 = torch.nn.Conv2d(3, WIDTH, 16, 16, bias=False)
        self.class_embedding = torch.nn.Parameter(torch.randn(WIDTH))
        self.positional_embedding = torch.nn.Parameter(torch.randn(197, WIDTH))
        self.ln_pre = torch.nn.LayerNorm(WIDTH)
        self.transformer = torch.nn.Linear(WIDTH, WIDTH)
        self.proj = torch.nn.Parameter(torch.randn(WIDTH, 512))

    def _pool(self, tokens):
        return tokens[:, 0], tokens[:, 1:]


class FakeClip(torch.nn.Module):
    """A CLIP model with a text tower of ids to 512 numbers and the tiny image tower above."""

    def __init__(self):
        super().__init__()
        self.visual = FakeVisual()
        self.words = torch.nn.Embedding(64, 512)

    def encode_text(self, tokens):
        return self.words(tokens).mean(dim=1)


def fake_tokenizer(texts):
    return torch.tensor([[len(text) % 64, 1, 2] for text in texts])


@pytest.fixture
def winclip(monkeypatch):
    """The worker module, importing a stand-in for ``open_clip``."""
    fake = types.SimpleNamespace(
        create_model=lambda name, pretrained=None: FakeClip(), get_tokenizer=lambda name: fake_tokenizer
    )
    monkeypatch.setitem(sys.modules, "open_clip", fake)
    return load_worker("winclip")


def data(shots=2, **extra):
    return {**spec("fit", {}, shots), "test": {"random_weights": True}, "worker": "", **extra}


@pytest.fixture
def python():
    found = ml_python()
    if not has_modules(found, "torch, open_clip"):
        pytest.skip("the ML Python has no torch or open_clip")
    return found


def spec(op, inputs, shots=2):
    return {
        "protocol": _protocol.PROTOCOL_VERSION,
        "job": "j1",
        "op": op,
        "family": "ano-winclip",
        "family_version": 1,
        "worker": str(WORKER),
        "device": "cpu",
        "threads": 2,
        "seed": 0,
        "params": {"object_name": "bottle", "shots": shots},
        "component": {"model": "ViT-B-16", "weights": None},
        "inputs": inputs,
        "out_dir": "out",
        "test": {"random_weights": True},
    }


@slow
def test_fit_keeps_the_windows_of_the_shots_and_scores_every_normal_image(python, tmp_path):
    normal = images(tmp_path, 3)
    normal.append({"id": "bad", "path": str(tmp_path / "missing.png")})
    code, lines = run(python, tmp_path, spec("fit", {"images": normal}))
    assert code == 0, lines
    result = lines[-1]["result"]
    assert result["normal_images"] == 3 and result["skipped"] == ["bad"] and result["shots"] == 2
    assert result["grid"] == [14, 14] and result["bank_rows"] == 2 * (196 + 169 + 144)
    assert any(line["type"] == "warning" for line in lines)
    bank = np.load(tmp_path / "out" / "bank.npz")
    assert bank["scale1"].shape == (392, 512) and bank["scale2"].shape == (338, 512)
    assert bank["scale3"].shape == (288, 512) and bank["owners2"].shape == (338,)
    assert bank["scales"].tolist() == [1, 2, 3]
    assert np.load(tmp_path / "out" / "normal_scores.npy").shape == (3,)
    assert json.loads((tmp_path / "out" / "normal_ids.json").read_text()) == ["i0", "i1", "i2"]
    assert np.load(tmp_path / "out" / "normal_vectors.npy").shape == (3, 512)


@slow
def test_fit_with_no_normal_image_gives_an_empty_bank(python, tmp_path):
    code, lines = run(python, tmp_path, spec("fit", {"images": []}))
    assert code == 0, lines
    assert lines[-1]["result"]["shots"] == 0 and lines[-1]["result"]["bank_rows"] == 0
    assert np.load(tmp_path / "out" / "normal_scores.npy").shape == (0,)
    assert json.loads((tmp_path / "out" / "normal_ids.json").read_text()) == []


@slow
def test_predict_works_zero_shot_and_with_a_bank(python, tmp_path):
    code, _ = run(python, tmp_path, spec("fit", {"images": []}))
    assert code == 0
    zero_dir = tmp_path / "zero"
    zero_dir.mkdir()
    pictures = images(tmp_path, 2, start=10)
    code, lines = run(
        python, zero_dir, spec("predict", {"images": pictures, "bank": str(tmp_path / "out" / "bank.npz")})
    )
    assert code == 0, lines
    result = lines[-1]["result"]
    assert result["scored"] == 2 and result["skipped"] == []
    scores = np.load(zero_dir / "out" / "image_scores.npy")
    assert scores.shape == (2,) and ((scores >= 0) & (scores <= 1)).all()
    heat = np.load(zero_dir / "out" / "anomaly" / "i10.npy")
    assert heat.shape == (14, 14) and heat.dtype == np.float16
    assert json.loads((zero_dir / "out" / "ids.json").read_text()) == ["i10", "i11"]
    assert np.load(zero_dir / "out" / "vectors.npy").shape == (2, 512)
    normal = images(tmp_path, 2)
    fit_dir = tmp_path / "fitted"
    fit_dir.mkdir()
    code, _ = run(python, fit_dir, spec("fit", {"images": normal}))
    assert code == 0
    few_dir = tmp_path / "few"
    few_dir.mkdir()
    code, lines = run(
        python,
        few_dir,
        spec("predict", {"images": normal[:1] + pictures, "bank": str(fit_dir / "out" / "bank.npz")}),
    )
    assert code == 0, lines
    few = np.load(few_dir / "out" / "image_scores.npy")
    assert few.shape == (3,) and few[0] < few[1:].min()  # an image of the bank is closest to it


@slow
def test_predict_with_no_image_writes_empty_results(anomaly_checks, tmp_path):
    anomaly_checks(run, spec).empty_predict({"images": []}, 512)


@slow
def test_self_check(anomaly_checks):
    anomaly_checks(run, spec).self_check(["text", "windows", "map"])


@slow
def test_predict_that_resumes_scores_only_the_images_an_earlier_attempt_left(anomaly_checks, tmp_path):
    anomaly_checks(run, spec).predict_resumes({"images": images(tmp_path, 2)})


def test_in_process_fit_keeps_the_windows_of_the_shots_and_scores_every_normal_image(winclip, tmp_path):
    normal = images(tmp_path, 3)
    normal.append({"id": "bad", "path": str(tmp_path / "missing.png")})
    result, bank, lines = fit_in_process(winclip, tmp_path, normal, data())
    assert result["normal_images"] == 3 and result["skipped"] == ["bad"] and result["shots"] == 2
    assert result["grid"] == [14, 14] and result["bank_rows"] == 2 * (196 + 169 + 144)
    assert any(line["type"] == "warning" for line in lines)
    assert bank["scale1"].shape == (392, 512) and bank["scale2"].shape == (338, 512)
    assert bank["scale3"].shape == (288, 512) and bank["owners2"].shape == (338,)
    assert bank["scales"].tolist() == [1, 2, 3]
    assert np.load(tmp_path / "out" / "normal_scores.npy").shape == (3,)
    assert json.loads((tmp_path / "out" / "normal_ids.json").read_text()) == ["i0", "i1", "i2"]
    assert np.load(tmp_path / "out" / "normal_vectors.npy").shape == (3, 512)


def test_in_process_fit_with_no_normal_image_gives_an_empty_bank(winclip, tmp_path):
    result, bank, _ = fit_in_process(winclip, tmp_path, [], data())
    assert result["shots"] == 0 and result["bank_rows"] == 0 and bank["scale2"].shape == (0, 512)
    assert np.load(tmp_path / "out" / "normal_scores.npy").shape == (0,)
    assert json.loads((tmp_path / "out" / "normal_ids.json").read_text()) == []


def predict(winclip, folder, inputs):
    """Run ``predict`` in this process, its output in ``folder``; returns the result."""
    live = _protocol.Session("j1", io.StringIO())
    return winclip.Family({**data(), "inputs": inputs, "out_dir": str(folder / "out")}).predict(live)


def test_in_process_predict_works_zero_shot_and_with_a_bank(winclip, tmp_path):
    pictures = images(tmp_path, 2, start=10)
    result = predict(winclip, tmp_path / "zero", {"images": pictures})
    assert result["scored"] == 2 and result["skipped"] == [] and result["foreground_mask"] is False
    zero = tmp_path / "zero" / "out"
    scores = np.load(zero / "image_scores.npy")
    assert scores.shape == (2,) and ((scores >= 0) & (scores <= 1)).all()
    heat = np.load(zero / "anomaly" / "i10.npy")
    assert heat.shape == (14, 14) and heat.dtype == np.float16
    assert json.loads((zero / "ids.json").read_text()) == ["i10", "i11"]
    assert np.load(zero / "vectors.npy").shape == (2, 512)
    normal = images(tmp_path, 2)
    _, bank, _ = fit_in_process(winclip, tmp_path / "fitted", normal, data())
    bank_file = tmp_path / "fitted" / "out" / "bank.npz"
    assert bank["scale1"].shape[0] > 0
    predict(winclip, tmp_path / "few", {"images": normal[:1] + pictures, "bank": str(bank_file)})
    few = np.load(tmp_path / "few" / "out" / "image_scores.npy")
    assert few.shape == (3,) and few[0] < few[1:].min()  # an image of the bank is closest to it


def test_in_process_predict_with_an_unreadable_image_skips_it(winclip, tmp_path):
    pictures = images(tmp_path, 1) + [{"id": "bad", "path": str(tmp_path / "missing.png")}]
    result = predict(winclip, tmp_path, {"images": pictures})
    assert result["scored"] == 1 and result["skipped"] == ["bad"]


def test_in_process_self_check_passes_the_three_checks(winclip):
    live = _protocol.Session("j1", io.StringIO())
    assert winclip.Family(data()).self_check(live) == {"ok": True, "checks": ["text", "windows", "map"]}


def test_the_weights_of_the_component_are_loaded_and_a_missing_file_is_refused(winclip, tmp_path):
    file = tmp_path / "w.safetensors"
    saved = FakeClip()
    safetensors_torch.save_file(saved.state_dict(), str(file))
    loaded = winclip.Family({**data(), "test": {}, "component": {"weights": str(file)}})
    loaded.load()
    assert torch.equal(loaded.model.words.weight, saved.words.weight)
    missing = winclip.Family({**data(), "test": {}, "component": {"weights": str(tmp_path / "none")}})
    with pytest.raises(FileNotFoundError, match="weights file not found"):
        missing.load()
