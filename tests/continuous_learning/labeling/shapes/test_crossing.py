"""Tests of shapes.crossing."""

import numpy as np

from continuous_learning.labeling.shapes import crossing
from continuous_learning.labeling.shapes.crossing import crossings, rings_cross

SQUARE = [(0.1, 0.1), (0.5, 0.1), (0.5, 0.5), (0.1, 0.5)]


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


def test_crossings_counts_the_same_when_the_pairs_are_split_into_blocks(monkeypatch):
    rng = np.random.default_rng(3)
    ring = [tuple(point) for point in rng.random((60, 2))]
    whole = crossings(ring)
    monkeypatch.setattr(crossing, "PAIRS_PER_BLOCK", 7)
    assert whole > 0
    assert crossings(ring) == whole
    assert crossings([(0, 0), (1, 1), (1, 0), (0, 1)]) == 1


def test_rings_cross_finds_a_hole_that_touches_the_outline_and_a_ring_that_crosses_itself():
    outer = [(0, 0), (10, 0), (10, 10), (0, 10)]
    assert not rings_cross([outer, [(2, 2), (2, 4), (4, 4), (4, 2)]])
    assert rings_cross([outer, [(0, 5), (3, 7), (3, 3)]])  # a vertex of the hole on the outline
    assert rings_cross([outer, [(5, 5), (12, 6), (5, 7)]])  # the hole pokes out
    assert rings_cross([[(0, 0), (1, 1), (1, 0), (0, 1)]])
    assert not rings_cross([])
