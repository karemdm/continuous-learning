"""The worker of ``ano-efficientad`` end to end through ``run.py``: a teacher with random weights and noise as
penalty images (nothing is downloaded), a few training steps. Marked ``ml``: skipped when the ML Python lacks
torch or timm.
"""

import json
import os
import subprocess
import sys
from functools import cache
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from continuous_learning.ml.core.runner import RUN_SCRIPT
from continuous_learning.ml.workers import _protocol

WORKER = Path(RUN_SCRIPT).parent / "efficientad.py"
pytestmark = pytest.mark.ml


def ml_python():
    return os.environ.get("CONTINUOUS_LEARNING_ML_PYTHON") or sys.executable


@cache
def has_torch(python):
    found = subprocess.run(
        [python, "-c", "import torch, timm"], capture_output=True, timeout=300, check=False
    )
    return found.returncode == 0


@pytest.fixture
def python():
    found = ml_python()
    if not has_torch(found):
        pytest.skip("the ML Python has no torch or timm")
    return found


def images(folder, count, start=0, group=None):
    items = []
    for number in range(start, start + count):
        pixels = np.random.default_rng(number).integers(0, 255, (40, 40, 3), dtype=np.uint8)
        path = folder / f"i{number}.png"
        Image.fromarray(pixels).save(path)
        items.append({"id": f"i{number}", "path": str(path), "group": group or f"g{number}"})
    return items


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


def run(python, folder, data):
    path = folder / f"{data['op']}.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    done = subprocess.run(
        [python, "-u", str(RUN_SCRIPT), str(path)], cwd=folder, capture_output=True, text=True, timeout=900
    )
    lines = [json.loads(line) for line in done.stdout.splitlines() if line.strip()]
    return done.returncode, lines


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


def test_fit_without_a_readable_image_fails(python, tmp_path):
    code, lines = run(
        python, tmp_path, spec("fit", {"images": [{"id": "x", "path": str(tmp_path / "no.png")}]})
    )
    assert code != 0
    assert lines[-1]["type"] == "error"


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


def test_predict_with_no_image_writes_empty_results(python, tmp_path):
    code, _ = run(python, tmp_path, spec("fit", {"images": images(tmp_path, 3)}))
    assert code == 0
    predict_dir = tmp_path / "predict"
    predict_dir.mkdir()
    code, lines = run(
        python, predict_dir, spec("predict", {"images": [], "bank": str(tmp_path / "out" / "bank.npz")})
    )
    assert code == 0, lines
    assert lines[-1]["result"]["scored"] == 0
    assert np.load(predict_dir / "out" / "image_scores.npy").shape == (0,)
    assert np.load(predict_dir / "out" / "vectors.npy").shape == (0, 384)


def test_self_check(python, tmp_path):
    code, lines = run(python, tmp_path, spec("self_check", {}))
    assert code == 0, lines
    result = lines[-1]["result"]
    assert result["ok"] is True and result["checks"] == ["teacher", "student", "autoencoder"]
