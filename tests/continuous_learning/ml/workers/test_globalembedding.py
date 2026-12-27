"""The worker of ``ano-embedding`` end to end through ``run.py``: DINOv3 ViT-S/16 with random weights
(nothing is downloaded) at 64 px. Marked ``ml``: skipped when the ML Python lacks torch or timm.
"""

from pathlib import Path

import numpy as np
import pytest
from tests.continuous_learning.ml.workers.conftest import images, run

from continuous_learning.ml.core.runner import RUN_SCRIPT
from continuous_learning.ml.workers import _protocol

WORKER = Path(RUN_SCRIPT).parent / "globalembedding.py"
pytestmark = pytest.mark.ml


def spec(op, inputs):
    return {
        "protocol": _protocol.PROTOCOL_VERSION,
        "job": "j1",
        "op": op,
        "family": "ano-embedding",
        "family_version": 1,
        "worker": str(WORKER),
        "device": "cpu",
        "threads": 2,
        "seed": 0,
        "params": {"resolution": 64, "k": 1},
        "component": {"model": "vit_small_patch16_dinov3", "weights": None},
        "inputs": inputs,
        "out_dir": "out",
        "test": {"random_weights": True},
    }


def test_fit_keeps_one_row_per_normal_image_and_scores_each_against_the_others(python, tmp_path):
    code, lines = run(python, tmp_path, spec("fit", {"images": images(tmp_path, 4)}))
    assert code == 0, lines
    result = lines[-1]["result"]
    assert result["normal_images"] == 4 and result["patches"] == 4 and result["grid"] == [1, 1]
    assert result["foreground_mask"] is False
    bank = np.load(tmp_path / "out" / "bank.npz")
    assert bank["tokens"].shape == (4, 384) and not bool(bank["masked"])
    assert np.load(tmp_path / "out" / "normal_scores.npy").shape == (4,)
    assert np.load(tmp_path / "out" / "normal_vectors.npy").shape == (4, 384)


def test_predict_gives_one_cell_maps_equal_to_the_image_scores(python, tmp_path):
    code, _ = run(python, tmp_path, spec("fit", {"images": images(tmp_path, 3)}))
    assert code == 0
    other = tmp_path / "other"
    other.mkdir()
    bank = str(tmp_path / "out" / "bank.npz")
    code, lines = run(python, other, spec("predict", {"images": images(other, 2, start=10), "bank": bank}))
    assert code == 0, lines
    scores = np.load(other / "out" / "image_scores.npy")
    heat = np.load(other / "out" / "anomaly" / "i10.npy")
    assert heat.shape == (1, 1) and abs(float(heat[0, 0]) - float(scores[0])) < 1e-2
    assert np.load(other / "out" / "vectors.npy").shape == (2, 384)


def test_an_image_in_the_bank_scores_zero_against_itself(python, tmp_path):
    pictures = images(tmp_path, 3)
    code, _ = run(python, tmp_path, spec("fit", {"images": pictures}))
    assert code == 0
    other = tmp_path / "again"
    other.mkdir()
    bank = str(tmp_path / "out" / "bank.npz")
    code, _ = run(python, other, spec("predict", {"images": pictures[:1], "bank": bank}))
    assert code == 0 and float(np.load(other / "out" / "image_scores.npy")[0]) < 1e-3


def test_the_self_check_passes(python, tmp_path):
    code, lines = run(python, tmp_path, spec("self_check", {}))
    assert code == 0 and lines[-1]["result"]["ok"] is True, lines
