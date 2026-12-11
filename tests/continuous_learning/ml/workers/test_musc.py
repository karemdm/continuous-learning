"""The worker of ``ano-musc`` end to end through ``run.py``: a ViT-S/14 encoder with random
weights (nothing is downloaded) at 56 px (a 4 x 4 grid). Marked ``ml``: skipped when the
ML Python lacks torch or timm.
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

WORKER = Path(RUN_SCRIPT).parent / "musc.py"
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


def spec(op, inputs, share=0.3):
    return {
        "protocol": _protocol.PROTOCOL_VERSION,
        "job": "j1",
        "op": op,
        "family": "ano-musc",
        "family_version": 1,
        "worker": str(WORKER),
        "device": "cpu",
        "threads": 2,
        "seed": 0,
        "params": {"resolution": 56, "closest_share": share, "batch_size": 2},
        "component": {"model": "vit_small_patch14_dinov2", "weights": None},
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


def test_fit_keeps_the_normal_features_and_scores_each_against_the_others(python, tmp_path):
    normal = images(tmp_path, 4)
    normal.append({"id": "bad", "path": str(tmp_path / "missing.png")})
    code, lines = run(python, tmp_path, spec("fit", {"images": normal}))
    assert code == 0, lines
    result = lines[-1]["result"]
    assert result["normal_images"] == 4 and result["skipped"] == ["bad"] and result["grid"] == [4, 4]
    assert result["bank_rows"] == 4 * 16
    assert any(line["type"] == "warning" for line in lines)
    bank = np.load(tmp_path / "out" / "bank.npz")
    assert bank["tokens"].shape == (4, 16, 4 * 384) and bank["tokens"].dtype == np.float16
    assert bank["ids"].tolist() == ["i0", "i1", "i2", "i3"]
    assert bank["groups"].tolist() == ["g0", "g1", "g2", "g3"]
    assert np.load(tmp_path / "out" / "normal_scores.npy").shape == (4,)
    assert json.loads((tmp_path / "out" / "normal_ids.json").read_text()) == ["i0", "i1", "i2", "i3"]
    assert np.load(tmp_path / "out" / "normal_vectors.npy").shape == (4, 384)


def test_fit_with_no_normal_image_gives_an_empty_bank_and_one_group_scores_nothing(python, tmp_path):
    code, lines = run(python, tmp_path, spec("fit", {"images": []}))
    assert code == 0, lines
    assert lines[-1]["result"]["bank_rows"] == 0
    assert np.load(tmp_path / "out" / "normal_scores.npy").shape == (0,)
    one = tmp_path / "one"
    one.mkdir()
    code, lines = run(python, one, spec("fit", {"images": images(one, 2, group="same")}))
    assert code == 0, lines
    assert json.loads((one / "out" / "normal_ids.json").read_text()) == []


def test_predict_scores_a_pool_with_no_bank_and_with_one(python, tmp_path):
    code, _ = run(python, tmp_path, spec("fit", {"images": []}))
    assert code == 0
    zero = tmp_path / "zero"
    zero.mkdir()
    pictures = images(tmp_path, 4, start=10)
    bank = str(tmp_path / "out" / "bank.npz")
    code, lines = run(python, zero, spec("predict", {"images": pictures, "bank": bank}))
    assert code == 0, lines
    result = lines[-1]["result"]
    assert result["scored"] == 4 and result["pool"] == 4 and result["skipped"] == []
    assert np.load(zero / "out" / "image_scores.npy").shape == (4,)
    assert json.loads((zero / "out" / "ids.json").read_text()) == ["i10", "i11", "i12", "i13"]
    heat = np.load(zero / "out" / "anomaly" / "i10.npy")
    assert heat.shape == (4, 4) and heat.dtype == np.float16
    assert np.load(zero / "out" / "vectors.npy").shape == (4, 384)
    fitted = tmp_path / "fitted"
    fitted.mkdir()
    code, _ = run(python, fitted, spec("fit", {"images": images(fitted, 3)}))
    assert code == 0
    many = tmp_path / "many"
    many.mkdir()
    code, lines = run(
        python, many, spec("predict", {"images": pictures[:2], "bank": str(fitted / "out" / "bank.npz")})
    )
    assert code == 0, lines
    assert lines[-1]["result"]["pool"] == 5


def test_predict_rescores_the_bank_in_its_own_pool_for_the_threshold(python, tmp_path):
    """The score of an image depends on the size of its pool: the Normal scores come from the predict pool."""
    code, _ = run(python, tmp_path, spec("fit", {"images": images(tmp_path, 3)}))
    assert code == 0
    fit_scores = np.load(tmp_path / "out" / "normal_scores.npy")
    assert fit_scores.shape == (3,)
    pool = tmp_path / "pool"
    pool.mkdir()
    code, lines = run(
        python,
        pool,
        spec("predict", {"images": images(pool, 5, start=10), "bank": str(tmp_path / "out" / "bank.npz")}),
    )
    assert code == 0, lines
    scores = np.load(pool / "out" / "normal_scores.npy")
    assert scores.shape == (3,) and json.loads((pool / "out" / "normal_ids.json").read_text()) == [
        "i0",
        "i1",
        "i2",
    ]
    assert not np.allclose(scores, fit_scores)  # scored against 7 other images, not 2


def test_predict_with_no_image_writes_empty_results(python, tmp_path):
    code, _ = run(python, tmp_path, spec("fit", {"images": []}))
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
    assert result["ok"] is True and result["checks"] == ["shape", "norm", "outlier"]
