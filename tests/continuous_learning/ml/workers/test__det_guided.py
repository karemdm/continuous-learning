"""The guided regions of the matching workers: boxes, no region and the join with the automatic ones."""

import importlib.util
import sys

import numpy as np

from continuous_learning.ml.core.runner import RUN_SCRIPT

WORKERS = RUN_SCRIPT.parent


def load_module():
    """Import the module the way run.py does: its neighbours are on the path."""
    sys.path.insert(0, str(WORKERS))
    try:
        spec = importlib.util.spec_from_file_location("det_guided_under_test", WORKERS / "_det_guided.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(WORKERS))
    return module


guided = load_module()


def regions(count: int, dim: int = 3) -> dict:
    """``count`` regions with masks of a 4 x 4 image."""
    return {
        "boxes": np.full((count, 4), 0.25, np.float32),
        "vectors": np.ones((count, dim), np.float32),
        "masks": np.ones((count, 4, 4), bool),
    }


def test_relative_box_turns_pixels_into_shares():
    assert guided.relative_box(np.asarray([16, 12, 48, 36]), 48, 64) == [0.25, 0.25, 0.5, 0.5]


def test_no_region_keeps_the_size_of_an_embedding():
    empty = guided.empty_regions(5)
    assert empty["boxes"].shape == (0, 4) and empty["vectors"].shape == (0, 5)


def test_nothing_guided_gives_the_automatic_regions_themselves():
    automatic = regions(2)
    assert guided.joined(automatic, guided.empty_regions(3), True) is automatic


def test_the_guided_regions_come_after_the_automatic_ones_with_their_masks():
    both = guided.joined(regions(2), regions(1), True)
    assert both["boxes"].shape == (3, 4) and both["vectors"].shape == (3, 3) and both["masks"].shape[0] == 3
    assert "masks" not in guided.joined(regions(2), regions(1), False)


class FakeSam:
    """Gives one full mask and one empty mask for every prompt."""

    def decode(self, found, size, points, labels, box, multi):
        """Two masks of the image size, the second empty."""
        full = np.ones(size, bool)
        return [full, np.zeros(size, bool)], None


def test_each_prompt_gives_the_box_of_its_non_empty_mask():
    grid = np.ones((2, 2, 3), np.float32)
    found = guided.prompted_regions(FakeSam(), {}, grid, np.asarray([[0, 0]]), np.ones((1, 3)), (8, 8), True)
    assert (
        found["boxes"].shape == (1, 4)
        and found["vectors"].shape == (1, 3)
        and found["masks"].shape == (1, 8, 8)
    )
