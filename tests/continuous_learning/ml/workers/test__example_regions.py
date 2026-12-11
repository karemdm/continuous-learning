"""The shared steps of the region workers by example: the masks, the grid, the network left to a subclass."""

import importlib.util
import sys
from pathlib import Path

import numpy as np

from continuous_learning.ml.core.runner import RUN_SCRIPT

WORKERS = Path(RUN_SCRIPT).parent


def load_module():
    """Import the module the way run.py does: its neighbours are on the path."""
    sys.path.insert(0, str(WORKERS))
    try:
        spec = importlib.util.spec_from_file_location(
            "example_regions_under_test", WORKERS / "_example_regions.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(WORKERS))
    return module


shared = load_module()


def test_a_mask_is_squashed_with_the_nearest_pixel():
    mask = np.zeros((10, 20), dtype=bool)
    mask[:, :10] = True
    small = shared.squash_mask(mask, 4)
    assert small.shape == (4, 4) and small.dtype == bool and small[:, :2].all() and not small[:, 2:].any()


def test_a_plane_is_brought_to_the_grid_by_the_mean_of_blocks():
    plane = np.zeros((4, 4), dtype=np.float32)
    plane[:2, :2] = 1.0
    plane[2:, 2:] = 0.5
    assert np.array_equal(shared.pool_to_grid(plane, 2), np.array([[1.0, 0.0], [0.0, 0.5]], np.float32))


def test_the_base_family_leaves_the_network_to_a_subclass(tmp_path):
    family = shared.Family({"out_dir": str(tmp_path)})
    for call in (family.load, lambda: family.class_planes(np.zeros((1, 1, 3), np.uint8), {}, np.zeros(1))):
        try:
            call()
        except NotImplementedError:
            continue
        raise AssertionError("expected NotImplementedError")


def test_a_family_keeps_the_threshold_of_its_method():
    class Strict(shared.Family):
        THRESHOLD = 0.7

    assert shared.Family({}).THRESHOLD == shared.THRESHOLD == 0.5 and Strict({}).THRESHOLD == 0.7
