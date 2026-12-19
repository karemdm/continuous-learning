"""Tests of shapes.mask_pixels."""

import io

import numpy as np
import pytest
from PIL import Image

from continuous_learning.core.errors_labels import MaskInvalid, MaskTooLarge
from continuous_learning.labeling.shapes import mask_pixels as shapes_module
from continuous_learning.labeling.shapes.mask_pixels import (
    decode_png,
    encode_png,
    mask_extent,
    mask_name,
    rle_decode,
    rle_encode,
)

WIDTH, HEIGHT = 120, 80


def grid():
    return np.mgrid[:HEIGHT, :WIDTH]


def disc(cx, cy, radius):
    rows, cols = grid()
    return (cols - cx) ** 2 + (rows - cy) ** 2 < radius**2


FIXTURES = {
    "disc": disc(60, 40, 30),
    "small disc": disc(15, 15, 9),
    "ring": disc(60, 40, 35) & ~disc(60, 40, 14),
    "two parts": disc(25, 25, 15) | disc(90, 55, 20),
    "band": np.abs(grid()[1] - 1.4 * grid()[0]) < 9,
    "square": (grid()[0] >= 10) & (grid()[0] < 50) & (grid()[1] >= 30) & (grid()[1] < 70),
}


def test_rle_round_trip_and_coco_order():
    mask = np.array([[0, 1], [1, 1]], dtype=bool)
    rle = rle_encode(mask)
    assert rle == {"size": [2, 2], "counts": [1, 3]}  # column-major: 0, 1, 1, 1
    assert np.array_equal(rle_decode(rle, 2, 2), mask)
    assert rle_encode(np.ones((1, 2), dtype=bool))["counts"] == [0, 2]
    assert rle_encode(np.zeros((0, 2), dtype=bool))["counts"] == []
    for name, mask in FIXTURES.items():
        assert np.array_equal(rle_decode(rle_encode(mask), WIDTH, HEIGHT), mask), name


@pytest.mark.parametrize(
    "rle",
    [
        None,
        {"size": [3, 2], "counts": [4]},
        {"size": [2, 2], "counts": "abc"},
        {"size": [2, 2], "counts": [1, -1, 4]},
        {"size": [2, 2], "counts": [1.5, 2.5]},
        {"size": [2, 2], "counts": [1, 2]},
        {"size": [2, 2], "counts": 4},
        {"size": 5, "counts": [4]},
        {"size": "22", "counts": [4]},
    ],
)
def test_rle_decode_refuses_bad_run_lengths(rle):
    with pytest.raises(MaskInvalid):
        rle_decode(rle, 2, 2, 7)


def test_png_round_trip_is_1_bit():
    mask = FIXTURES["ring"]
    data = encode_png(mask)
    with Image.open(io.BytesIO(data)) as image:
        assert image.mode == "1"
    assert np.array_equal(decode_png(data, WIDTH, HEIGHT), mask)


def png_of(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def test_decode_png_reads_grey_colour_palette_and_transparency():
    grey = np.zeros((2, 3), dtype=np.uint8)
    grey[0, 1] = 255
    assert decode_png(png_of(Image.fromarray(grey)), 3, 2).sum() == 1
    rgba = np.zeros((2, 3, 4), dtype=np.uint8)
    rgba[1, 2] = (200, 0, 0, 255)
    rgba[0, 0] = (200, 0, 0, 0)  # transparent: not set
    assert decode_png(png_of(Image.fromarray(rgba)), 3, 2).tolist() == [[False] * 3, [False, False, True]]
    rgb = np.zeros((2, 3, 3), dtype=np.uint8)
    rgb[0, 0] = (0, 0, 9)
    assert decode_png(png_of(Image.fromarray(rgb)), 3, 2).sum() == 1
    palette = Image.fromarray(grey).convert("P")
    assert decode_png(png_of(palette), 3, 2).sum() == 1


def test_decode_png_refuses_other_sizes_formats_and_large_files(monkeypatch):
    data = encode_png(np.ones((2, 3), dtype=bool))
    with pytest.raises(MaskInvalid):
        decode_png(data, 4, 2)
    with pytest.raises(MaskInvalid):
        decode_png(b"not a png", 3, 2)
    buffer = io.BytesIO()
    Image.new("L", (3, 2)).save(buffer, format="BMP")
    with pytest.raises(MaskInvalid):
        decode_png(buffer.getvalue(), 3, 2)
    monkeypatch.setattr(shapes_module, "MASK_BYTES_MAX", 10)
    with pytest.raises(MaskTooLarge):
        decode_png(data, 3, 2)


def test_mask_name_and_extent():
    mask = np.zeros((4, 8), dtype=bool)
    mask[1:3, 2:4] = True
    assert mask_name("o3", mask) == mask_name("o3", mask.copy())
    assert mask_name("o3", mask) != mask_name("o3", ~mask)
    assert mask_name("o3", mask).startswith("o3-") and mask_name("o3", mask).endswith(".png")
    assert mask_extent(mask) == ([0.25, 0.25, 0.25, 0.5], 0.125)
