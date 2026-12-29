"""The worker of ``ano-anomalydino`` end to end through ``run.py``: DINOv2 ViT-S/14 with random weights
(nothing is downloaded) at 56 px, so a patch grid of 4 x 4. Marked ``ml``: skipped when the ML Python lacks
torch or timm.
"""

import json
from pathlib import Path

import numpy as np
import pytest
from tests.continuous_learning.ml.workers.conftest import images, run

from continuous_learning.ml.core.runner import RUN_SCRIPT
from continuous_learning.ml.workers import _protocol

WORKER = Path(RUN_SCRIPT).parent / "anomalydino.py"
pytestmark = [pytest.mark.ml, pytest.mark.slow]


def spec(op, inputs, mask="auto"):
    return {
        "protocol": _protocol.PROTOCOL_VERSION,
        "job": "j1",
        "op": op,
        "family": "ano-anomalydino",
        "family_version": 1,
        "worker": str(WORKER),
        "device": "cpu",
        "threads": 2,
        "seed": 0,
        "params": {"resolution": 56, "k": 1, "foreground_mask": mask},
        "component": {"model": "vit_small_patch14_dinov2", "weights": None},
        "inputs": inputs,
        "out_dir": "out",
        "test": {"random_weights": True},
    }


def test_fit_writes_the_bank_and_the_leave_one_out_scores(python, tmp_path):
    normal = images(tmp_path, 3)
    normal.append({"id": "bad", "path": str(tmp_path / "missing.png")})
    code, lines = run(python, tmp_path, spec("fit", {"images": normal}, mask="off"))
    assert code == 0, lines
    result = lines[-1]["result"]
    assert result["normal_images"] == 3 and result["skipped"] == ["bad"]
    assert result["grid"] == [4, 4] and result["patches"] == 48 and result["foreground_mask"] is False
    assert any(line["type"] == "warning" for line in lines)
    bank = np.load(tmp_path / "out" / "bank.npz")
    assert bank["tokens"].shape == (48, 384) and bank["tokens"].dtype == np.float16
    assert bank["owners"].tolist() == [0] * 16 + [1] * 16 + [2] * 16
    scores = np.load(tmp_path / "out" / "normal_scores.npy")
    assert scores.shape == (3,) and (scores > 0).all()
    assert json.loads((tmp_path / "out" / "normal_ids.json").read_text()) == ["i0", "i1", "i2"]
    vectors = np.load(tmp_path / "out" / "normal_vectors.npy").astype(np.float32)
    assert vectors.shape == (3, 384) and np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-2)


def test_fit_with_one_group_has_no_leave_one_out(python, tmp_path):
    code, lines = run(python, tmp_path, spec("fit", {"images": images(tmp_path, 2, group="same")}))
    assert code == 0, lines
    assert np.load(tmp_path / "out" / "normal_scores.npy").shape == (0,)
    assert json.loads((tmp_path / "out" / "normal_ids.json").read_text()) == []


def test_fit_without_a_readable_image_fails(anomaly_checks):
    anomaly_checks(run, spec).unreadable_fit_fails()


def test_predict_scores_a_normal_image_zero_and_others_above(python, tmp_path):
    normal = images(tmp_path, 2)
    code, _ = run(python, tmp_path, spec("fit", {"images": normal}, mask="off"))
    assert code == 0
    bank = str(tmp_path / "out" / "bank.npz")
    predict_dir = tmp_path / "predict"
    predict_dir.mkdir()
    others = images(tmp_path, 2, start=10)
    code, lines = run(python, predict_dir, spec("predict", {"images": normal[:1] + others, "bank": bank}))
    assert code == 0, lines
    result = lines[-1]["result"]
    assert result["scored"] == 3 and result["total"] == 3 and result["skipped"] == []
    scores = np.load(predict_dir / "out" / "image_scores.npy")
    assert scores[0] == pytest.approx(0.0, abs=1e-3)
    assert (scores[1:] > scores[0]).all()
    assert json.loads((predict_dir / "out" / "ids.json").read_text()) == ["i0", "i10", "i11"]
    vectors = np.load(predict_dir / "out" / "vectors.npy")
    assert vectors.shape == (3, 384) and vectors.dtype == np.float16
    heat = np.load(predict_dir / "out" / "anomaly" / "i10.npy")
    assert heat.shape == (4, 4) and heat.dtype == np.float16


def test_self_check(anomaly_checks):
    anomaly_checks(run, spec).self_check()


def test_predict_with_no_image_writes_empty_results(anomaly_checks, tmp_path):
    anomaly_checks(run, spec).empty_predict({"images": images(tmp_path, 2)}, 384, mask="off")


def test_predict_that_resumes_scores_only_the_images_an_earlier_attempt_left(python, tmp_path):
    normal = images(tmp_path, 2)
    assert run(python, tmp_path, spec("fit", {"images": normal}, mask="off"))[0] == 0
    asked = spec(
        "predict", {"images": images(tmp_path, 3, start=10), "bank": str(tmp_path / "out" / "bank.npz")}
    )
    predict_dir = tmp_path / "predict"
    predict_dir.mkdir()
    assert run(python, predict_dir, asked)[0] == 0
    first = np.load(predict_dir / "out" / "image_scores.npy")
    (predict_dir / "out" / "scored" / "i11.npz").unlink()  # the image a stop left unscored
    code, lines = run(python, predict_dir, asked)
    assert code == 0, lines
    steps = [line for line in lines if line["type"] == "progress" and line["phase"] == "score"]
    assert (steps[0]["done"], steps[0]["kept"]) == (2, 2) and (steps[-1]["done"], steps[-1]["total"]) == (
        3,
        3,
    )
    assert lines[-1]["result"]["scored"] == 3
    assert np.allclose(np.load(predict_dir / "out" / "image_scores.npy"), first, atol=1e-5)
    asked["params"]["k"] = 2  # other settings: nothing kept
    code, lines = run(python, predict_dir, asked)
    assert [line.get("kept", 0) for line in lines if line["type"] == "progress" and line["phase"] == "score"][
        0
    ] == 0
