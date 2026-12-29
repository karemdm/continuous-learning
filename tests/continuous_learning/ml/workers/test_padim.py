"""The worker of ``ano-padim`` end to end through ``run.py``: ResNet-18 with random weights (nothing is
downloaded) at 64 px, so a patch grid of 8 x 8 and 16 features per position. Marked ``ml``: skipped when the
ML Python lacks torch or timm.
"""

import json
from pathlib import Path

import numpy as np
import pytest
from tests.continuous_learning.ml.workers.conftest import images, load_worker, run

from continuous_learning.ml.core.runner import RUN_SCRIPT
from continuous_learning.ml.workers import _protocol

WORKER = Path(RUN_SCRIPT).parent / "padim.py"
pytestmark = pytest.mark.ml


def spec(op, inputs):
    return {
        "protocol": _protocol.PROTOCOL_VERSION,
        "job": "j1",
        "op": op,
        "family": "ano-padim",
        "family_version": 1,
        "worker": str(WORKER),
        "device": "cpu",
        "threads": 2,
        "seed": 0,
        "params": {"resolution": 64, "features": 16},
        "component": {"model": "resnet18", "weights": None},
        "inputs": inputs,
        "out_dir": "out",
        "test": {"random_weights": True},
    }


def test_fit_writes_the_bank_and_the_leave_one_out_scores(python, tmp_path):
    normal = images(tmp_path, 3)
    normal.append({"id": "bad", "path": str(tmp_path / "missing.png")})
    code, lines = run(python, tmp_path, spec("fit", {"images": normal}))
    assert code == 0, lines
    result = lines[-1]["result"]
    assert result["normal_images"] == 3 and result["skipped"] == ["bad"]
    assert (
        result["grid"] == [8, 8]
        and result["patches"] == 192
        and result["features"] == 16
        and result["foreground_mask"] is False
    )
    assert any(line["type"] == "warning" for line in lines)
    bank = np.load(tmp_path / "out" / "bank.npz")
    assert bank["mean"].shape == (64, 16) and bank["inverse"].shape == (64, 16, 16)
    assert bank["indices"].shape == (16,) and bank["grid"].tolist() == [8, 8] and not bool(bank["masked"])
    scores = np.load(tmp_path / "out" / "normal_scores.npy")
    assert scores.shape == (3,) and (scores > 0).all()
    assert json.loads((tmp_path / "out" / "normal_ids.json").read_text()) == ["i0", "i1", "i2"]
    vectors = np.load(tmp_path / "out" / "normal_vectors.npy").astype(np.float32)
    assert vectors.shape == (3, 448) and np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-2)


def test_fit_with_one_group_has_no_leave_one_out(python, tmp_path):
    code, lines = run(python, tmp_path, spec("fit", {"images": images(tmp_path, 2, group="same")}))
    assert code == 0, lines
    assert np.load(tmp_path / "out" / "normal_scores.npy").shape == (0,)
    assert json.loads((tmp_path / "out" / "normal_ids.json").read_text()) == []


def test_fit_without_a_readable_image_fails(anomaly_checks):
    anomaly_checks(run, spec).unreadable_fit_fails()


def test_predict_scores_a_normal_image_below_the_others(python, tmp_path):
    normal = images(tmp_path, 2)
    code, _ = run(python, tmp_path, spec("fit", {"images": normal}))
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
    assert scores[0] > 0 and (scores[1:] > scores[0]).all()
    assert json.loads((predict_dir / "out" / "ids.json").read_text()) == ["i0", "i10", "i11"]
    vectors = np.load(predict_dir / "out" / "vectors.npy")
    assert vectors.shape == (3, 448) and vectors.dtype == np.float16
    heat = np.load(predict_dir / "out" / "anomaly" / "i10.npy")
    assert heat.shape == (8, 8) and heat.dtype == np.float16


def test_self_check(anomaly_checks):
    anomaly_checks(run, spec).self_check()


def test_predict_with_no_image_writes_empty_results(anomaly_checks, tmp_path):
    anomaly_checks(run, spec).empty_predict({"images": images(tmp_path, 2)}, 448)


def test_the_covariances_are_inverted_on_one_thread_and_the_threads_given_back(monkeypatch):
    torch = pytest.importorskip("torch")
    family = load_worker("padim").Family(spec("fit", {}))
    inverse, seen = torch.linalg.inv, []

    def counted(matrices):
        seen.append(torch.get_num_threads())
        return inverse(matrices)

    monkeypatch.setattr(torch.linalg, "inv", counted)
    before = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        matrices = np.eye(4) * 2.0 + np.random.default_rng(0).random((5, 4, 4)) * 0.01
        assert np.allclose(family.invert(matrices), np.linalg.inv(matrices))
        assert seen == [1] and torch.get_num_threads() == 2
    finally:
        torch.set_num_threads(before)


def test_a_fit_that_resumes_keeps_the_bank_and_the_scores_made(anomaly_checks):
    anomaly_checks(run, spec).fit_resumes()
