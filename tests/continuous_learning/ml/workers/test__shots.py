"""The choice of the shots of a class (NumPy and Pillow only)."""

import numpy as np
from PIL import Image

from continuous_learning.ml.workers import _shots


def candidate(image_id: str, area: float, look: list[float]) -> _shots.Candidate:
    return _shots.Candidate(image_id, image_id, np.ones((2, 2), bool), np.asarray(look, np.float32), area)


def test_the_first_shot_is_the_largest_region_and_the_next_is_the_most_unlike():
    looks = [np.array([1.0, 0.0]), np.array([0.99, 0.14]), np.array([0.0, 1.0])]
    assert _shots.choose_shots([0.2, 0.5, 0.1], looks, 2) == [1, 2]
    assert _shots.choose_shots([0.2, 0.5, 0.1], looks, 1) == [1]


def test_a_tie_goes_to_the_earlier_image_and_there_are_never_more_shots_than_images():
    looks = [np.array([1.0, 0.0]), np.array([0.0, 1.0])]
    assert _shots.choose_shots([0.3, 0.3], looks, 4) == [0, 1]


def test_a_flat_picture_has_a_zero_thumbnail_and_another_has_unit_length():
    flat = _shots.thumbnail(Image.new("RGB", (30, 20), (9, 9, 9)))
    assert not flat.any()
    noisy = Image.fromarray(np.random.default_rng(0).integers(0, 255, (30, 20, 3), dtype=np.uint8))
    assert abs(float(np.linalg.norm(_shots.thumbnail(noisy))) - 1.0) < 1e-5


def test_the_shots_change_without_an_image_only_when_it_was_picked_or_the_pool_is_full():
    pool = [candidate("x", 0.1, [1, 0]), candidate("y", 0.5, [1, 0]), candidate("z", 0.3, [0, 1])]
    found = {0: pool}
    prompts = _shots.pick_prompts(found, 1)
    assert prompts[0] == [("y", pool[1].mask)]
    changed = _shots.left_out_prompts(found, 1, prompts)
    assert sorted(changed) == ["y"] and changed["y"][0][0][0] == "z"
    limited = _shots.left_out_prompts(found, 2, _shots.pick_prompts(found, 2, limit=2), limit=2)
    assert sorted(limited) == ["x", "y"]  # leaving x out lets z into the first two


def test_a_class_whose_only_image_is_left_out_has_no_shot():
    found = {0: [candidate("x", 0.4, [1, 0])]}
    prompts = _shots.pick_prompts(found, 2)
    assert _shots.left_out_prompts(found, 2, prompts) == {"x": {}}
    assert _shots.choose(found[0], 2, "x") == []
