import numpy as np
import pytest

from continuous_learning.labeling.checks.issues import ISLANDS, SELF_INTERSECTION, TINY, Limits
from continuous_learning.labeling.checks.shape_checks import (
    crossings,
    mask_issues,
    polygon_issues,
    polygon_share,
)
from continuous_learning.labeling.shapes.geometry import Polygon

LIMITS = Limits()
SQUARE = [(0.1, 0.1), (0.5, 0.1), (0.5, 0.5), (0.1, 0.5)]


def polygon(object_id, points, holes=()):
    item = {"id": object_id, "kind": "polygon", "class": "c001", "points": [list(p) for p in points]}
    if holes:
        item["holes"] = [[list(p) for p in ring] for ring in holes]
    return item


def kinds(issues):
    return [(item.object_id, item.kind) for item in issues]


def test_a_simple_ring_does_not_cross_itself():
    assert crossings(SQUARE) == 0
    assert crossings(SQUARE[:3]) == 0
    assert crossings([]) == 0


def test_a_bow_tie_crosses_once():
    assert crossings([(0, 0), (1, 1), (1, 0), (0, 1)]) == 1


def test_a_concave_ring_does_not_count_as_crossing():
    arrow = [(0, 0), (4, 0), (4, 4), (2, 1), (0, 4)]
    assert crossings(arrow) == 0
    comb = [(0, 0), (6, 0), (6, 4), (5, 4), (5, 1), (3, 1), (3, 4), (1, 4), (1, 1), (0, 1)]
    assert crossings(comb) == 0


def test_a_rotated_square_and_a_star_are_told_apart():
    rotated = [(0.5, 0.0), (1.0, 0.5), (0.5, 1.0), (0.0, 0.5)]
    assert crossings(rotated) == 0
    star = [(0.5, 0.0), (0.8, 1.0), (0.0, 0.4), (1.0, 0.4), (0.2, 1.0)]
    assert crossings(star) == 5


def test_an_edge_touching_another_edge_counts_and_edges_sharing_a_vertex_do_not():
    touching = [(0, 0), (4, 0), (4, 4), (2, 0), (0, 4)]  # a vertex lies on the first edge
    assert crossings(touching) >= 1
    collinear = [(0, 0), (2, 0), (4, 0), (4, 4)]  # straight run through a vertex
    assert crossings(collinear) == 0


def test_a_ring_with_a_long_edge_over_many_vertices_is_checked_fast():
    ring = [(np.cos(a), np.sin(a)) for a in np.linspace(0, 2 * np.pi, 2000, endpoint=False)]
    assert crossings(ring) == 0


def test_the_share_of_a_polygon_is_its_outer_ring_minus_its_holes():
    hole = [(0.2, 0.2), (0.3, 0.2), (0.3, 0.3), (0.2, 0.3)]
    assert polygon_share(Polygon(tuple(SQUARE))) == pytest.approx(0.16)
    assert polygon_share(Polygon(tuple(SQUARE), (tuple(hole),))) == pytest.approx(0.15)
    assert polygon_share(Polygon(tuple(SQUARE[:2]))) == 0.0
    assert polygon_share(Polygon(tuple(SQUARE[::-1]))) == pytest.approx(0.16)


def test_a_tiny_polygon_is_found_with_its_area_and_pixels():
    objects = [polygon("o1", [(0.1, 0.1), (0.12, 0.1), (0.1, 0.12)]), polygon("o2", SQUARE)]
    [issue] = polygon_issues(objects, 1000, 1000, LIMITS)
    assert (issue.object_id, issue.kind) == ("o1", TINY)
    assert issue.values == {"area": 0.0002, "min_area": 0.0005, "pixels": 200.0}


def test_a_zero_area_polygon_is_tiny():
    line = polygon("o1", [(0.1, 0.1), (0.3, 0.3), (0.5, 0.5)])
    assert kinds(polygon_issues([line], 100, 100, LIMITS)) == [("o1", TINY)]


def test_a_crossing_polygon_reports_its_crossings_and_a_crossing_hole_counts_too():
    bow = polygon("o1", [(0.1, 0.1), (0.9, 0.9), (0.9, 0.1), (0.1, 0.9)])
    [issue] = polygon_issues([bow], 100, 100, LIMITS)
    assert (issue.kind, issue.values) == (SELF_INTERSECTION, {"crossings": 1})
    hole = [(0.2, 0.2), (0.4, 0.4), (0.4, 0.2), (0.2, 0.4)]
    holed = polygon("o2", [(0, 0), (1, 0), (1, 1), (0, 1)], [hole])
    assert kinds(polygon_issues([holed], 100, 100, LIMITS)) == [("o2", SELF_INTERSECTION)]


def test_an_item_that_is_not_a_polygon_or_is_malformed_is_skipped():
    objects = [
        {"id": "o1", "kind": "box", "bbox": [0, 0, 0.01, 0.01]},
        {"id": "o2", "kind": "polygon", "points": [1]},
    ]
    assert polygon_issues(objects, 100, 100, LIMITS) == []


def blobs(count, size=1, shape=(60, 80)):
    gap = size + 2
    pixels = np.zeros(shape, dtype=bool)
    pixels[5:30, 5:40] = True
    for number in range(count):
        row, col = 40 + (number // 10) * gap, 2 + (number % 10) * gap
        pixels[row : row + size, col : col + size] = True
    return pixels


def test_a_mask_with_many_tiny_islands_is_flagged_with_the_numbers():
    [issue] = mask_issues("o1", blobs(6), LIMITS)
    assert issue.kind == ISLANDS
    assert issue.values == {"tiny": 6, "parts": 7, "tiny_pixels": 6, "min_pixels": 16}


def test_the_island_count_is_inclusive_and_the_largest_part_never_counts():
    assert mask_issues("o1", blobs(4), LIMITS) == []
    assert kinds(mask_issues("o1", blobs(5), LIMITS)) == [("o1", ISLANDS)]
    assert mask_issues("o1", blobs(5), Limits(island_count=6)) == []
    assert mask_issues("o1", blobs(5, size=4), LIMITS) == []  # 16 pixels is not under 16
    assert kinds(mask_issues("o1", blobs(5, size=4), Limits(island_pixels=17))) == [("o1", ISLANDS)]
    bits = np.zeros((20, 20), dtype=bool)
    bits[::4, ::4] = True  # 25 single pixels: one is the largest part, 24 are tiny
    assert mask_issues("o2", bits, LIMITS)[0].values["tiny"] == 24


def test_corner_touching_pixels_are_separate_islands():
    pixels = np.zeros((30, 30), dtype=bool)
    pixels[0:10, 0:10] = True
    for step in range(6):
        pixels[11 + 2 * step, 11 + 2 * step] = True
        pixels[12 + 2 * step, 12 + 2 * step] = True
    found = mask_issues("o1", pixels, LIMITS)
    assert found[0].kind == ISLANDS and found[0].values["tiny"] == 12


def test_an_empty_or_tiny_mask_is_tiny_and_never_an_islands_issue():
    empty = np.zeros((100, 100), dtype=bool)
    [issue] = mask_issues("o1", empty, LIMITS)
    assert (issue.kind, issue.values["area"], issue.values["pixels"]) == (TINY, 0.0, 0)
    one = empty.copy()
    one[3, 3] = True
    assert kinds(mask_issues("o2", one, LIMITS)) == [("o2", TINY)]
    big = np.ones((40, 40), dtype=bool)
    assert mask_issues("o3", big, LIMITS) == []


def test_the_area_of_a_mask_is_the_share_of_all_its_parts():
    pixels = np.zeros((100, 100), dtype=bool)
    pixels[0:2, 0:2] = True
    pixels[50:53, 50:52] = True  # 4 + 6 = 10 pixels of 10000 = 0.001
    assert mask_issues("o1", pixels, LIMITS) == []
    [issue] = mask_issues("o1", pixels, Limits(min_area=0.002))
    assert issue.values["area"] == 0.001
