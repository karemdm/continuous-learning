"""The worker of ``ano-winclip`` end to end through ``run.py``: OpenCLIP ViT-B/16 with random weights
(nothing is downloaded). Marked ``ml``: skipped when the ML Python lacks torch or open_clip.
"""

import json
from pathlib import Path

import numpy as np
import pytest
from tests.continuous_learning.ml.workers.conftest import has_modules, images, ml_python, run

from continuous_learning.ml.core.runner import RUN_SCRIPT
from continuous_learning.ml.workers import _protocol

WORKER = Path(RUN_SCRIPT).parent / "winclip.py"
pytestmark = [pytest.mark.ml, pytest.mark.slow]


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


def test_fit_with_no_normal_image_gives_an_empty_bank(python, tmp_path):
    code, lines = run(python, tmp_path, spec("fit", {"images": []}))
    assert code == 0, lines
    assert lines[-1]["result"]["shots"] == 0 and lines[-1]["result"]["bank_rows"] == 0
    assert np.load(tmp_path / "out" / "normal_scores.npy").shape == (0,)
    assert json.loads((tmp_path / "out" / "normal_ids.json").read_text()) == []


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


def test_predict_with_no_image_writes_empty_results(anomaly_checks, tmp_path):
    anomaly_checks(run, spec).empty_predict({"images": []}, 512)


def test_self_check(anomaly_checks):
    anomaly_checks(run, spec).self_check(["text", "windows", "map"])


def test_predict_that_resumes_scores_only_the_images_an_earlier_attempt_left(anomaly_checks, tmp_path):
    anomaly_checks(run, spec).predict_resumes({"images": images(tmp_path, 2)})
