"""The worker of ``ano-efficientad`` end to end through ``run.py``: a teacher with random weights and noise as
penalty images (nothing is downloaded), a few training steps. Marked ``ml``: skipped when the ML Python lacks
torch or timm.
"""

import json
from pathlib import Path

import numpy as np
import pytest
from tests.continuous_learning.ml.workers.conftest import fit_in_process, images, load_worker, run

from continuous_learning.ml.core.runner import RUN_SCRIPT
from continuous_learning.ml.workers import _protocol

WORKER = Path(RUN_SCRIPT).parent / "efficientad.py"
pytestmark = [pytest.mark.ml, pytest.mark.slow]


def spec(op, inputs, steps=2):
    return {
        "protocol": _protocol.PROTOCOL_VERSION,
        "job": "j1",
        "op": op,
        "family": "ano-efficientad",
        "family_version": 1,
        "worker": str(WORKER),
        "device": "cpu",
        "threads": 2,
        "seed": 0,
        "params": {"steps": steps, "batch_size": 2},
        "component": {"model": "small", "weights": None},
        "inputs": inputs,
        "out_dir": "out",
        "test": {"random_weights": True},
    }


def test_fit_trains_and_leaves_whole_groups_out(python, tmp_path):
    normal = images(tmp_path, 12)
    normal.append({"id": "bad", "path": str(tmp_path / "missing.png")})
    code, lines = run(python, tmp_path, spec("fit", {"images": normal}))
    assert code == 0, lines
    result = lines[-1]["result"]
    assert result["normal_images"] == 12 and result["skipped"] == ["bad"] and result["steps"] == 2
    assert result["trained_on"] == 7 and result["left_out"] == 5  # at least 5 are left out
    assert result["grid"] == [64, 64] and result["foreground_mask"] is False
    assert any(line["type"] == "warning" for line in lines)
    bank = np.load(tmp_path / "out" / "bank.npz")
    assert bank["scale"].shape == (4,) and bank["ids"].tolist() == [f"i{n}" for n in range(12)]
    assert (
        bank["mean"].shape == (1, 384, 1, 1)
        and "student.conv1.weight" in bank.files
        and "ae.0.weight" in bank.files
    )
    scores = np.load(tmp_path / "out" / "normal_scores.npy")
    ids = json.loads((tmp_path / "out" / "normal_ids.json").read_text())
    assert scores.shape == (len(ids),) and len(ids) == result["left_out"]
    assert np.load(tmp_path / "out" / "normal_vectors.npy").shape == (12, 384)


def test_fit_with_one_group_trains_on_all_and_leaves_none_out(python, tmp_path):
    code, lines = run(python, tmp_path, spec("fit", {"images": images(tmp_path, 2, group="same")}))
    assert code == 0, lines
    assert lines[-1]["result"]["left_out"] == 0
    assert np.load(tmp_path / "out" / "normal_scores.npy").shape == (0,)


def test_fit_without_a_readable_image_fails(anomaly_checks):
    anomaly_checks(run, spec).unreadable_fit_fails()


def test_predict_writes_a_map_a_score_and_an_embedding_per_image(python, tmp_path):
    normal = images(tmp_path, 4)
    code, _ = run(python, tmp_path, spec("fit", {"images": normal}))
    assert code == 0
    predict_dir = tmp_path / "predict"
    predict_dir.mkdir()
    code, lines = run(
        python,
        predict_dir,
        spec(
            "predict",
            {
                "images": normal[:1] + images(tmp_path, 1, start=10),
                "bank": str(tmp_path / "out" / "bank.npz"),
            },
        ),
    )
    assert code == 0, lines
    # predicting says "score", not the "bank" of learning
    assert {line["phase"] for line in lines if line["type"] == "progress"} == {"score"}
    result = lines[-1]["result"]
    assert result["scored"] == 2 and result["total"] == 2 and result["skipped"] == []
    assert np.load(predict_dir / "out" / "image_scores.npy").shape == (2,)
    assert json.loads((predict_dir / "out" / "ids.json").read_text()) == ["i0", "i10"]
    heat = np.load(predict_dir / "out" / "anomaly" / "i10.npy")
    assert heat.shape == (64, 64) and heat.dtype == np.float16
    assert np.load(predict_dir / "out" / "vectors.npy").shape == (2, 384)


def test_predict_with_no_image_writes_empty_results(anomaly_checks, tmp_path):
    anomaly_checks(run, spec).empty_predict({"images": images(tmp_path, 3)}, 384)


def test_self_check(anomaly_checks):
    anomaly_checks(run, spec).self_check(["teacher", "student", "autoencoder"])


def test_a_training_stopped_at_a_step_goes_on_from_there_and_ends_as_in_one_go(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("timm")
    worker = load_worker("efficientad")
    monkeypatch.setattr(worker._checkpoint, "SAVE_EVERY", 2)
    normal, data = images(tmp_path, 6), spec("fit", {}, steps=5)
    _, one_go, _ = fit_in_process(worker, tmp_path / "one", normal, data)
    fit_in_process(worker, tmp_path / "two", normal, data, step=3)  # the app closed after step 3
    assert (tmp_path / "two" / "out" / "checkpoint" / "last.pt").is_file()  # the run folder keeps it
    _, again, lines = fit_in_process(worker, tmp_path / "two", normal, data)  # the job made again
    train = [line for line in lines if line.get("phase") == "train"]
    assert (train[0]["done"], train[0]["kept"], train[-1]["done"], train[-1]["kept"]) == (3, 3, 5, 3)
    assert any(line.get("message") == "resumed after step 3" for line in lines)
    assert not (tmp_path / "two" / "out" / "checkpoint").exists()  # trained: nothing left to go on from
    assert all(np.allclose(again[name], one_go[name], atol=1e-5) for name in one_go if name != "ids")


def test_predict_that_resumes_scores_only_the_images_an_earlier_attempt_left(anomaly_checks, tmp_path):
    anomaly_checks(run, spec).predict_resumes({"images": images(tmp_path, 3)})
