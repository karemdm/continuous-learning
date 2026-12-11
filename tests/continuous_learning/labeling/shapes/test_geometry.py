"""Tests of shapes.geometry."""

import numpy as np
import pytest

from continuous_learning.core.errors_labels import ShapeDegenerate, ShapeInvalid
from continuous_learning.labeling.shapes import geometry as shapes_module
from continuous_learning.labeling.shapes.geometry import (
    clean_ring,
    inside,
    mask_to_polygons,
    polygon_to_mask,
    rasterize,
    ring_area,
    simplify,
    trace,
)
from continuous_learning.labeling.shapes.mask_pixels import iou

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


def fill(polygons):
    painted = np.zeros((HEIGHT, WIDTH), dtype=bool)
    for polygon in polygons:
        painted |= polygon_to_mask(polygon, WIDTH, HEIGHT)
    return painted


@pytest.mark.parametrize("name", sorted(FIXTURES))
def test_mask_to_polygon_to_mask_keeps_the_pixels(name):
    mask = FIXTURES[name]
    assert np.array_equal(fill(mask_to_polygons(mask, 0)), mask)
    assert iou(fill(mask_to_polygons(mask)), mask) > 0.98  # the default tolerance


@pytest.mark.parametrize("name", sorted(FIXTURES))
def test_polygon_to_mask_to_polygon_round_trip_keeps_iou_above_0_98(name):
    first = mask_to_polygons(FIXTURES[name])
    painted = fill(first)
    again = fill(mask_to_polygons(painted))
    assert iou(painted, again) > 0.98


def test_a_ring_has_one_hole_and_parts_are_largest_first():
    (ring,) = mask_to_polygons(FIXTURES["ring"])
    assert len(ring.holes) == 1
    big, small = mask_to_polygons(FIXTURES["two parts"])
    assert ring_area(big.points) > ring_area(small.points)


def test_pixels_touching_by_a_corner_are_separate_parts():
    mask = np.zeros((4, 4), dtype=bool)
    mask[1, 1] = mask[2, 2] = True
    rings = trace(mask)
    assert len(rings) == 2
    assert all(len(ring) == 4 and ring_area(ring) == 1.0 for ring in rings)
    assert trace(np.zeros((3, 3), dtype=bool)) == []


def test_mask_to_polygons_in_pixels_and_empty_mask():
    mask = np.zeros((4, 6), dtype=bool)
    mask[1:3, 2:5] = True
    (polygon,) = mask_to_polygons(mask, 0, relative=False)
    assert sorted(polygon.points) == [(2.0, 1.0), (2.0, 3.0), (5.0, 1.0), (5.0, 3.0)]
    assert mask_to_polygons(np.zeros((4, 6), dtype=bool)) == []


def test_rasterize_fills_by_pixel_centre_with_even_odd_holes():
    outer = [(0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0)]
    hole = [(1.0, 1.0), (3.0, 1.0), (3.0, 3.0), (1.0, 3.0)]
    filled = rasterize([outer, hole], 5, 5)
    assert int(filled.sum()) == 12
    assert not filled[2, 2] and filled[0, 0] and not filled[4, 4]
    assert rasterize([], 3, 2).shape == (2, 3)
    assert not rasterize([[(-5.0, -5.0), (20.0, -5.0), (20.0, -1.0)]], 3, 2).any()


def test_simplify_keeps_short_rings_and_drops_close_vertices():
    square = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))
    assert simplify(square, 5.0) == square
    wavy = ((0.0, 0.0), (5.0, 0.1), (10.0, 0.0), (10.0, 10.0), (5.0, 9.9), (0.0, 10.0))
    assert len(simplify(wavy, 0.5)) == 4
    assert simplify(wavy, 0) == wavy
    flat = ((0.0, 0.0), (1.0, 0.0), (2.0, 0.0), (3.0, 0.0), (4.0, 0.0))
    assert simplify(flat, 1.0) == flat  # nothing with an area would be left
    repeated = ((0.0, 0.0), (0.0, 0.0), (3.0, 0.0), (3.0, 3.0), (0.0, 0.0), (0.0, 3.0))
    assert len(simplify(repeated, 0.1)) >= 3


def test_inside_uses_even_odd():
    square = ((0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0))
    assert inside((2.0, 2.0), square)
    assert not inside((5.0, 2.0), square)


def test_clean_ring_clamps_rounds_and_checks():
    ring = clean_ring([[-0.1, 0.0], [0.5, 0.0], [0.5, 0.0], [0.5, 1.2], [-0.1, 0.0]], 0, WIDTH, HEIGHT)
    assert ring == ((0.0, 0.0), (0.5, 0.0), (0.5, 1.0))
    for bad in ("abc", [[0.1, 0.2, 0.3]], [[0.1, "x"]], [[0.1, float("nan")]], [1, 2, 3]):
        with pytest.raises(ShapeInvalid):
            clean_ring(bad, 3, WIDTH, HEIGHT)
    with pytest.raises(ShapeDegenerate):
        clean_ring([[0.1, 0.1], [0.2, 0.2]], 0, WIDTH, HEIGHT)
    with pytest.raises(ShapeDegenerate):
        clean_ring([[0.1, 0.1], [0.2, 0.2], [0.3, 0.3]], 0, WIDTH, HEIGHT)


def test_clean_ring_keeps_a_ring_that_crosses_itself():
    """Issue #1163: the two lobes of a bow tie cancel in the signed area, but the even-odd rule fills them."""
    width, height = 256, 192
    bow_tie = [
        [20 / width, 20 / height],
        [60 / width, 20 / height],
        [20 / width, 60 / height],
        [60 / width, 60 / height],
    ]
    ring = clean_ring(bow_tie, 0, width, height)
    filled = rasterize([[(x * width, y * height) for x, y in ring]], width, height)
    assert 700 < int(filled.sum()) < 900  # two triangles of 400 pixels each
    sliver = [[0.1, 0.1], [0.1 + 0.2 / width, 0.1], [0.1 + 0.1 / width, 0.1 + 0.2 / height]]
    with pytest.raises(ShapeDegenerate):
        clean_ring(sliver, 0, width, height)  # no pixel of area and no pixel centre inside


def test_clean_ring_refuses_too_many_points(monkeypatch):
    monkeypatch.setattr(shapes_module, "POINTS_MAX", 3)
    with pytest.raises(ShapeInvalid):
        clean_ring([[0, 0], [1, 0], [1, 1], [0, 1]], 0, WIDTH, HEIGHT)
