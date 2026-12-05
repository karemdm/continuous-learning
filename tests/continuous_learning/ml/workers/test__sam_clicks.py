import numpy as np
import pytest

from continuous_learning.ml.workers import _sam_clicks as sc


def square(height=40, width=60, top=10, left=20, side=16):
    mask = np.zeros((height, width), dtype=bool)
    mask[top : top + side, left : left + side] = True
    return mask


class Reveal:
    """A decoder whose mask covers more of the square with each click."""

    def __init__(self, reference):
        self.reference = reference
        self.seen = []

    def __call__(self, points):
        self.seen.append(len(points))
        mask = self.reference.copy()
        mask[:, : 20 + 16 - 4 * len(points)] = False
        return mask


def test_iou_counts_the_overlap_and_two_empty_masks_agree():
    reference = square()
    assert sc.iou(reference, reference) == 1.0
    assert sc.iou(np.zeros_like(reference), np.zeros_like(reference)) == 1.0
    half = reference.copy()
    half[:, 28:] = False
    assert sc.iou(half, reference) == pytest.approx(0.5)


def test_the_middle_is_inside_the_region_far_from_its_edge():
    assert sc.middle(np.zeros((5, 5), dtype=bool)) is None
    row, column = sc.middle(square())
    assert 15 <= row <= 20 and 25 <= column <= 30
    ring = square(side=20)
    ring[13:27, 23:37] = False  # a frame: its middle is still on the frame
    row, column = sc.middle(ring)
    assert ring[row, column]


def test_shrink_keeps_small_masks_and_scales_large_ones():
    small = square()
    assert sc.shrink(small) is small
    large = np.zeros((1000, 500), dtype=bool)
    large[100:300, 100:200] = True
    shrunk = sc.shrink(large, side=100)
    assert shrunk.shape == (100, 50) and shrunk[15, 15] and not shrunk[50, 40]


def test_the_next_click_is_positive_on_a_miss_and_negative_on_a_spill():
    reference = square()
    x, y, label = sc.next_click(np.zeros_like(reference), reference)
    assert label == 1 and reference[int(y), int(x)]
    spill = reference.copy()
    spill[:, :15] = True
    x, y, label = sc.next_click(spill, reference)
    assert label == 0 and spill[int(y), int(x)] and not reference[int(y), int(x)]
    assert sc.next_click(reference, reference) is None


def test_clicks_to_reach_stops_at_the_target_or_gives_up():
    reference = square()
    assert sc.clicks_to_reach(lambda points: reference.copy(), reference) == (1, 1.0)
    found, best = sc.clicks_to_reach(lambda points: np.zeros_like(reference), reference, max_clicks=3)
    assert found is None and best == 0.0
    decoder = Reveal(reference)
    found, best = sc.clicks_to_reach(decoder, reference, target=0.9)
    assert found == decoder.seen[-1] and best >= 0.9 and decoder.seen == list(range(1, found + 1))
    with pytest.raises(ValueError):
        sc.clicks_to_reach(decoder, np.zeros_like(reference))
