import numpy as np
from PIL import Image

from continuous_learning.ml.segmentation import region_baseline


def line(tmp_path, left):
    pixels = np.zeros((20, 40), dtype=bool)
    pixels[:, left : left + 20] = True
    path = tmp_path / f"m{left}.png"
    Image.fromarray(pixels).save(path)
    return {
        "w": 40,
        "h": 20,
        "objects": [
            {"kind": "mask", "class": "a", "png": str(path)},
            {"kind": "polygon", "class": "b", "points": [[0.9, 0.0], [1.0, 0.0], [1.0, 1.0], [0.9, 1.0]]},
            {"kind": "box", "class": "a"},
            {"kind": "mask", "class": "z", "png": str(path)},
        ],
    }


def test_the_prior_is_the_mean_share_of_each_class_in_each_cell(tmp_path):
    prior = region_baseline.position_prior([line(tmp_path, 0), line(tmp_path, 20)], ["a", "b"])
    assert prior.shape == (2, 32, 32) and prior.dtype == np.float16
    assert np.isclose(float(prior[0, 5, 0]), 0.5) and np.isclose(float(prior[0, 5, 16]), 0.5)
    assert float(prior[1, 5, 31]) == 1.0 and float(prior[1, 5, 0]) == 0.0


def test_lines_without_a_size_count_for_nothing(tmp_path):
    assert not region_baseline.position_prior([{"w": 0, "h": 0}], ["a"]).any()
    assert not region_baseline.position_prior([], ["a"]).any()


def test_a_mask_of_another_size_is_stretched(tmp_path):
    Image.fromarray(np.ones((4, 4), dtype=bool)).save(tmp_path / "m.png")
    found = region_baseline.line_map(
        {"w": 8, "h": 6, "objects": [{"kind": "mask", "class": "a", "png": str(tmp_path / "m.png")}]}, ["a"]
    )
    assert found is not None and found.shape == (6, 8) and found.all()


def test_every_image_gets_the_same_file(tmp_path):
    probs = np.full((1, 32, 32), 0.25, dtype=np.float16)
    region_baseline.write_prior(tmp_path / "r", ["x", "y"], ["a"], probs)
    for name in ("x", "y"):
        with np.load(tmp_path / "r" / f"{name}.npz") as stored:
            assert list(stored["classes"]) == ["a"] and np.array_equal(stored["probs"], probs)


def test_the_card_keeps_the_main_numbers_of_the_measure():
    summary = {"status": "ok", "n": {"images": 3}, "miou": {"value": 0.2}, "classes": [], "dice": {}}
    assert region_baseline.baseline_summary(summary) == {
        "name": "position_prior",
        "status": "ok",
        "n": {"images": 3},
        "miou": {"value": 0.2},
        "dice": {},
    }
