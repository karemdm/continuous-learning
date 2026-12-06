import json

import numpy as np
import pytest
from PIL import Image

from continuous_learning.ml.workers._fake_masks import (
    FakeMasks,
    bounding_box,
    image_rng,
    image_size,
    learn,
    read_lines,
)


def png(path, left, top, right, bottom, size=(20, 10)):
    pixels = np.zeros((size[1], size[0]), dtype=bool)
    pixels[top:bottom, left:right] = True
    Image.fromarray(pixels).save(path, format="PNG")
    return str(path)


def test_the_box_around_a_mask_is_relative_and_an_empty_mask_has_none():
    mask = np.zeros((10, 20), dtype=bool)
    assert bounding_box(mask) is None
    mask[2:6, 5:15] = True
    assert bounding_box(mask) == [0.25, 0.2, 0.5, 0.4]


def test_the_mean_box_of_each_class_comes_from_masks_and_polygons(tmp_path):
    lines = [
        {
            "objects": [
                {"kind": "mask", "class": "a", "png": png(tmp_path / "1.png", 0, 0, 10, 5)},
                {"kind": "polygon", "class": "a", "points": [[0.5, 0.5], [1.0, 0.5], [1.0, 1.0]]},
                {"kind": "mask", "class": "a", "png": png(tmp_path / "empty.png", 0, 0, 0, 0)},
                {"kind": "box", "class": "a"},
                {"kind": "polygon", "class": "a", "points": []},
                {"kind": "mask", "class": "other", "png": "unused.png"},
            ]
        }
    ]
    model = learn(lines, ["a", "b"])
    assert model["a"] == {"bbox": [0.25, 0.25, 0.5, 0.5], "n": 2}
    assert model["b"] == {"bbox": [0.25, 0.25, 0.5, 0.5], "n": 0}  # no object: the middle of the image


def test_the_generator_is_the_same_for_the_same_bytes_and_seed():
    assert image_rng(b"x", 1).uniform() == image_rng(b"x", 1).uniform()
    assert image_rng(b"x", 1).uniform() != image_rng(b"x", 2).uniform()


def test_the_size_of_an_image_comes_from_its_bytes(tmp_path):
    path = tmp_path / "a.png"
    Image.fromarray(np.zeros((7, 9, 3), dtype=np.uint8)).save(path)
    assert image_size(path.read_bytes()) == (9, 7)
    assert image_size(b"not an image") is None


def test_read_lines_skips_blank_lines(tmp_path):
    path = tmp_path / "x.jsonl"
    path.write_text(json.dumps({"a": 1}) + "\n\n" + json.dumps({"a": 2}) + "\n", encoding="utf-8")
    assert read_lines(path) == [{"a": 1}, {"a": 2}]


def test_a_subclass_must_say_how_it_writes_an_image(tmp_path):
    worker = FakeMasks({})
    with pytest.raises(NotImplementedError):
        worker.write_image(tmp_path / "x.npz", b"", (1, 1), {})
    with pytest.raises(NotImplementedError):
        worker.check_image({}, b"", (1, 1))
