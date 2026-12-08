from types import SimpleNamespace

import pytest

from continuous_learning.core.errors_labels import ShapeInvalid
from continuous_learning.labeling.shapes.shape_pixels import shape_pixels


def payload(**changes):
    values = {"kind": "mask", "points": None, "holes": [], "rle": None, "png": None}
    return SimpleNamespace(**{**values, **changes})


def test_a_polygon_has_vertices_and_no_pixels():
    assert shape_pixels(payload(kind="polygon", points=[[0, 0], [1, 0], [0, 1]]), 0, 10, 10) is None
    with pytest.raises(ShapeInvalid):
        shape_pixels(payload(kind="polygon"), 3, 10, 10)
    with pytest.raises(ShapeInvalid):
        shape_pixels(payload(kind="polygon", points=[[0, 0]], png="x"), 0, 10, 10)


def test_a_mask_takes_either_run_length_or_a_png_and_keeps_its_file_without_them():
    assert shape_pixels(payload(), 0, 10, 10) is None
    with pytest.raises(ShapeInvalid):
        shape_pixels(payload(points=[[0, 0]]), 1, 10, 10)
    with pytest.raises(ShapeInvalid):
        shape_pixels(payload(rle={"size": [10, 10], "counts": [100]}, png="eA=="), 2, 10, 10)


def test_run_length_gives_the_pixels_of_the_image():
    mask = shape_pixels(payload(rle={"size": [2, 3], "counts": [6]}), 0, 3, 2)
    assert mask is not None and mask.shape == (2, 3) and not mask.any()
