"""SINE on timm: the canvas, the weights, the features of the examples and the probability of a class.

Marked ``ml``: skipped when the Python of the tests lacks torch or timm. A tiny SINE with random weights
stands in for the real one."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from continuous_learning.ml.core.runner import RUN_SCRIPT

torch = pytest.importorskip("torch")
pytest.importorskip("timm")
pytestmark = pytest.mark.ml

WORKERS = Path(RUN_SCRIPT).parent


def load_module():
    sys.path.insert(0, str(WORKERS))
    try:
        spec = importlib.util.spec_from_file_location("sine_under_test", WORKERS / "_sine.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(WORKERS))
    return module


sine = load_module()


@pytest.fixture(scope="module")
def tiny():
    torch.manual_seed(0)
    return sine.build_model(None, True, "cpu")


def picture(seed):
    return np.random.default_rng(seed).integers(0, 255, (sine.IMAGE, sine.IMAGE, 3), dtype=np.uint8)


def test_a_picture_is_normalised_at_the_top_left_of_the_zero_canvas():
    pixels = np.full((sine.IMAGE, sine.IMAGE, 3), 255, np.uint8)
    canvas = sine.canvas(pixels)
    assert canvas.shape == (1, 3, sine.PAD, sine.PAD)
    assert torch.allclose(canvas[0, 0, 0, 0], torch.tensor((1 - sine.MEAN[0]) / sine.STD[0]))
    assert not canvas[:, :, sine.IMAGE :, :].any() and not canvas[:, :, :, sine.IMAGE :].any()
    mask = sine.mask_canvas(np.ones((sine.IMAGE, sine.IMAGE), bool))
    assert mask.shape == (1, sine.PAD, sine.PAD) and float(mask.sum()) == sine.IMAGE**2


def test_the_features_cover_the_canvas_in_patches(tiny):
    with torch.inference_mode():
        features = sine.encode(tiny, picture(0))
    side = sine.PAD // sine.PATCH
    assert features.shape == (1, sine.TINY.features, side, side)


@pytest.mark.parametrize("shots", [1, 3])
def test_a_class_gets_a_probability_per_pixel_the_same_each_time(tiny, shots):
    mask = np.zeros((sine.IMAGE, sine.IMAGE), bool)
    mask[100:300, 150:350] = True
    with torch.inference_mode():
        examples = [(sine.encode(tiny, picture(seed)), mask) for seed in range(shots)]
        query = sine.encode(tiny, picture(9))
        first = sine.class_probability(tiny, examples, query, sine.IMAGE)
        again = sine.class_probability(tiny, examples, query, sine.IMAGE)
    assert first.shape == (sine.IMAGE, sine.IMAGE) and first.dtype == np.float32
    assert np.isfinite(first).all() and first.min() >= 0 and np.array_equal(first, again)


def test_the_weights_load_strictly_and_a_missing_one_is_refused(tiny, tmp_path):
    state = {name: value.clone() + 1 for name, value in tiny.state_dict().items()}
    torch.save({"model": {**state, "image_encoder.encoder.mask_token": torch.zeros(1)}}, tmp_path / "w.bin")
    fresh = sine.build_model(None, True, "cpu")
    sine.load_weights(fresh, tmp_path / "w.bin")
    assert all(torch.equal(fresh.state_dict()[name], value) for name, value in state.items())
    state.pop(next(iter(state)))
    torch.save(state, tmp_path / "short.bin")
    with pytest.raises(RuntimeError, match="missing"):
        sine.load_weights(fresh, tmp_path / "short.bin")


def test_without_the_checkpoint_the_real_network_is_not_built(tmp_path):
    with pytest.raises(FileNotFoundError):
        sine.build_model(tmp_path / "absent.bin", False, "cpu")
