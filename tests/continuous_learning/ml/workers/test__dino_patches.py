"""The DINOv2 patch tokens of the matching workers: the NumPy stand-in, and the real network built with random
weights when ``timm`` is installed (marked ``ml``)."""

import importlib.util
import sys

import numpy as np
import pytest

from continuous_learning.ml.core.runner import RUN_SCRIPT

WORKERS = RUN_SCRIPT.parent


def load_module():
    """Import the module the way run.py does: its neighbours are on the path."""
    sys.path.insert(0, str(WORKERS))
    try:
        spec = importlib.util.spec_from_file_location("dino_patches_under_test", WORKERS / "_dino_patches.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(WORKERS))
    return module


dino = load_module()


def test_the_fake_network_gives_the_mean_colour_of_each_patch():
    rgb = np.zeros((32, 48, 3), dtype=np.uint8)
    rgb[:, :24] = 255
    fake = dino.FakeDino({})
    fake.load()
    tokens = fake.patches(rgb)
    assert tokens.shape == (dino.FAKE_GRID, dino.FAKE_GRID, 4) and tokens.dtype == np.float32
    assert tokens[0, 0, 0] == pytest.approx(1.0) and tokens[0, -1, 0] == pytest.approx(0.0)
    assert np.array_equal(tokens, fake.patches(rgb))


def test_the_real_network_reads_its_component_and_needs_its_weights_file(tmp_path):
    adapter = dino.DinoAdapter({"component": {"dino": {"size": 224, "weights": str(tmp_path / "none.pth")}}})
    assert adapter.size == 224 and adapter.mean == [0.485, 0.456, 0.406]
    assert dino.DinoAdapter({}).size == dino.DEFAULT_DINO_SIZE
    pytest.importorskip("timm")
    with pytest.raises(FileNotFoundError):
        adapter.load()


@pytest.mark.ml
def test_the_real_network_with_random_weights_gives_a_grid_of_patch_tokens():
    pytest.importorskip("timm")
    adapter = dino.DinoAdapter({"component": {"dino": {"size": 56}}, "test": {"random_weights": True}})
    adapter.load()
    tokens = adapter.patches(np.full((40, 60, 3), 128, dtype=np.uint8))
    assert tokens.shape[:2] == (4, 4) and tokens.dtype == np.float32
