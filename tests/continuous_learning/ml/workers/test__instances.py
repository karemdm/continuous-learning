import importlib.util
import sys
from pathlib import Path

import numpy as np

from continuous_learning.ml.core.runner import RUN_SCRIPT
from continuous_learning.ml.segmentation.mask_predictions import read_instances

WORKERS = Path(RUN_SCRIPT).parent


def load_instances():
    """Import the module the way run.py does: its neighbours are on the path."""
    sys.path.insert(0, str(WORKERS))
    try:
        spec = importlib.util.spec_from_file_location("instances_under_test", WORKERS / "_instances.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(WORKERS))
    return module


instances = load_instances()


def test_the_runs_of_a_mask_add_up_to_the_pixels_and_start_with_background():
    mask = np.zeros((3, 4), dtype=bool)
    mask[1, 1:3] = True
    counts = instances.runs(mask)
    assert sum(counts) == 12 and counts[0] > 0
    full = np.ones((2, 2), dtype=bool)
    assert instances.runs(full) == [0, 4]


def test_the_file_written_is_read_back_by_the_core(tmp_path):
    first = np.zeros((6, 8), dtype=bool)
    first[1:4, 2:6] = True
    second = np.zeros((6, 8), dtype=bool)
    second[0, 0] = True
    path = tmp_path / "image.npz"
    instances.write_instances(path, (8, 6), [("c001", first, 0.9), ("c002", second, 0.4)])
    found = read_instances(path, ["c001", "c002"], (8, 6))
    assert [(item.class_id, round(item.score, 2)) for item in found] == [("c001", 0.9), ("c002", 0.4)]
    assert bool((found[0].mask == first).all()) and bool((found[1].mask == second).all())


def test_an_image_with_no_mask_is_an_empty_file(tmp_path):
    path = tmp_path / "empty.npz"
    instances.write_instances(path, (8, 6), [])
    assert read_instances(path, ["c001"], (8, 6)) == []


def test_mask_iou_gives_every_pair_and_zero_for_two_empty_masks():
    one = np.zeros((2, 2, 2), bool)
    one[0, 0] = True
    two = np.zeros((1, 2, 2), bool)
    two[0] = True
    found = instances.mask_iou(one, two)
    assert found.shape == (2, 1) and found.tolist() == [[0.5], [0.0]]
