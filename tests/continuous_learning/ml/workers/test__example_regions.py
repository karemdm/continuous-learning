"""The shared steps of the region workers by example: the prompts, leaving one image out, the grid."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
from PIL import Image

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


def candidate(image_id, area, look):
    """A made-up candidate: only its id, its area and its look matter to the choice."""
    unit = np.asarray(look, np.float32)
    return shared.Candidate(image_id, np.zeros((2, 2, 3), np.uint8), np.ones((2, 2), bool), unit, area)


def ids(chosen):
    return [item.image_id for item in chosen]


def test_the_largest_region_comes_first_then_the_most_unlike():
    looks = [np.array([1.0, 0.0]), np.array([0.9, 0.1]), np.array([0.0, 1.0])]
    assert shared.choose_shots([0.2, 0.5, 0.1], looks, 2) == [1, 2]
    assert shared.choose_shots([0.2, 0.5, 0.1], looks, 9) == [1, 2, 0]  # never more than there are


def test_a_prompt_is_chosen_again_without_the_image_and_never_holds_it():
    pool = [candidate("x", 0.2, [1, 0]), candidate("y", 0.5, [0, 1]), candidate("z", 0.3, [1, 0])]
    found = {0: pool, 1: pool[1:2]}
    prompts = shared.pick_prompts(found, 1)
    assert ids(shared.choose(pool, 1)) == ["y"] and ids(shared.choose(pool, 1, "y")) == ["z"]
    changed = shared.left_out_prompts(found, 1, prompts)
    assert set(changed) == {"y"}  # x and z are no prompt: leaving them out changes nothing
    assert changed["y"][0][0][0] is pool[2].image and 1 not in changed["y"]  # y was the only one of class 1


def test_a_class_with_more_candidates_than_the_pool_lets_the_next_one_in(monkeypatch):
    monkeypatch.setattr(shared, "MAX_CANDIDATES", 2)
    pool = [candidate("x", 0.2, [1, 0]), candidate("z", 0.3, [1, 0]), candidate("w", 0.9, [0, 1])]
    prompts = shared.pick_prompts({0: pool}, 1)
    assert ids(shared.choose(pool, 1)) == ["z"]  # w is beyond the pool of the version
    changed = shared.left_out_prompts({0: pool}, 1, prompts)
    assert set(changed) == {"x", "z"} and all(entry[0][0][0] is pool[2].image for entry in changed.values())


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


def test_a_thumbnail_has_zero_mean_and_unit_length_unless_flat():
    pixels = np.random.default_rng(0).integers(0, 255, (30, 40, 3), dtype=np.uint8)
    look = shared.thumbnail(Image.fromarray(pixels))
    assert look.shape == (shared.THUMB * shared.THUMB,) and abs(float(look.mean())) < 1e-5
    assert abs(float(np.linalg.norm(look)) - 1) < 1e-5
    assert not shared.thumbnail(Image.new("RGB", (8, 8), (9, 9, 9))).any()


def test_the_base_family_leaves_the_network_to_a_subclass(tmp_path):
    family = shared.Family({"out_dir": str(tmp_path)})
    for call in (family.load, lambda: family.class_planes(np.zeros((1, 1, 3), np.uint8), {}, np.zeros(1))):
        try:
            call()
        except NotImplementedError:
            continue
        raise AssertionError("expected NotImplementedError")
