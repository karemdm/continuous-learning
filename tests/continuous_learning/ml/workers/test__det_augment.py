"""The random training views of the box and instance fine-tunings: the objects follow the image."""

import itertools

import numpy as np
import pytest
from PIL import Image

from continuous_learning.ml.workers._det_augment import (
    View,
    apply_boxes,
    apply_image,
    apply_masks,
    augment_boxes,
    augment_masks,
    draw,
    level_of,
)

WIDTH, HEIGHT = 80, 60
BOX = np.array([[0.25, 0.2, 0.25, 0.5]], np.float32)  # x, y, w, h: pixels 20 to 40 across, 12 to 42 down


def picture() -> Image.Image:
    """Give a black image with a white rectangle where ``BOX`` is."""
    pixels = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    pixels[12:42, 20:40] = 255
    return Image.fromarray(pixels)


def white_box(image: Image.Image) -> list[float]:
    """Give the relative ``x, y, w, h`` of the white pixels of an image."""
    rows, cols = np.nonzero(np.asarray(image)[:, :, 0] > 127)
    width, height = image.size
    return [
        cols.min() / width,
        rows.min() / height,
        (cols.max() + 1 - cols.min()) / width,
        (rows.max() + 1 - rows.min()) / height,
    ]


@pytest.mark.parametrize(
    ("mirror", "flip", "turns"), list(itertools.product([False, True], [False, True], range(4)))
)
def test_the_box_and_the_mask_move_with_the_image(mirror, flip, turns):
    view = View(crop=(0.1, 0.05, 0.9, 0.95), mirror=mirror, flip=flip, turns=turns)
    image = apply_image(picture(), view)
    boxes, keep = apply_boxes(BOX, view, (WIDTH, HEIGHT))
    masks, kept = apply_masks((np.asarray(picture())[None, :, :, 0] > 127), view)
    assert keep.tolist() == [True] and kept.tolist() == [True]
    assert boxes[0].tolist() == pytest.approx(white_box(image), abs=1e-5)
    assert masks.shape[1:] == (image.size[1], image.size[0])
    assert np.array_equal(masks[0], np.asarray(image)[:, :, 0] > 127)


def test_a_box_mostly_cut_by_the_crop_is_left_out_and_one_partly_cut_is_clipped():
    boxes = np.array([[0.0, 0.0, 0.2, 0.2], [0.4, 0.4, 0.2, 0.2]], np.float32)
    moved, keep = apply_boxes(boxes, View(crop=(0.15, 0.0, 1.0, 1.0)), (100, 100))
    assert keep.tolist() == [False, True]
    assert moved[0].tolist() == pytest.approx([0.25 / 0.85, 0.4, 0.2 / 0.85, 0.2], abs=1e-5)


def test_none_without_rotations_leaves_the_image_as_it_is():
    rng = np.random.default_rng(0)
    assert all(draw(rng, "none", False) == View() for _ in range(5))
    image, boxes, labels = augment_boxes(picture(), BOX, np.array([3]), rng, {"augmentation": "none"})
    assert np.array_equal(np.asarray(image), np.asarray(picture()))
    assert boxes[0].tolist() == pytest.approx(BOX[0].tolist()) and labels.tolist() == [3]


def test_strong_crops_more_and_rotations_turn_the_image():
    rng = np.random.default_rng(1)
    light = [draw(rng, "light", False) for _ in range(200)]
    strong = [draw(rng, "strong", True) for _ in range(200)]
    assert (
        min(v.crop[2] - v.crop[0] for v in light) >= 0.8 and min(v.crop[2] - v.crop[0] for v in strong) < 0.7
    )
    assert {v.turns for v in light} == {0} and {v.turns for v in strong} == {0, 1, 2, 3}
    assert any(v.flip for v in strong) and not any(v.flip for v in light)
    assert {v.factors[2] for v in light} == {1.0} and len({v.factors[2] for v in strong}) > 1


def test_a_crop_that_would_leave_no_object_is_dropped():
    masks = np.zeros((1, HEIGHT, WIDTH), bool)
    masks[0, 0:3, 0:3] = True
    for seed in range(20):
        rng = np.random.default_rng(seed)
        _, moved, labels = augment_masks(picture(), masks, np.array([1]), rng, {"augmentation": "strong"})
        assert labels.tolist() == [1] and moved.sum() >= 4


def test_an_unknown_level_reads_as_light():
    assert level_of({}) == "light" and level_of({"augmentation": "wild"}) == "light"
    assert level_of({"augmentation": "strong"}) == "strong"
