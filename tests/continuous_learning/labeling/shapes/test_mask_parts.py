import numpy as np

from continuous_learning.labeling.shapes.mask_parts import connected_parts, kept_parts, row_runs


def test_a_mask_with_no_pixel_has_no_part():
    assert list(connected_parts(np.zeros((5, 5), dtype=bool))) == []


def test_separate_blobs_are_separate_parts_largest_first():
    mask = np.zeros((10, 20), dtype=bool)
    mask[0:2, 0:2] = True  # 4 pixels
    mask[5:9, 5:12] = True  # 28 pixels
    parts = list(connected_parts(mask))
    assert [int(part.sum()) for part in parts] == [28, 4]
    assert not (parts[0] & parts[1]).any()
    assert (parts[0] | parts[1]).sum() == mask.sum()


def test_pixels_that_touch_only_by_a_corner_are_not_one_part():
    mask = np.zeros((4, 4), dtype=bool)
    mask[0, 0] = True
    mask[1, 1] = True
    assert len(list(connected_parts(mask))) == 2


def test_a_u_shape_joined_below_is_one_part():
    mask = np.zeros((6, 7), dtype=bool)
    mask[0:5, 0] = True
    mask[0:5, 4] = True
    mask[5, 0:5] = True
    (part,) = connected_parts(mask)
    assert (part == mask).all()


def test_runs_are_listed_per_row():
    mask = np.zeros((2, 6), dtype=bool)
    mask[0, 1:3] = True
    mask[0, 4:6] = True
    mask[1, 0] = True
    assert row_runs(mask) == [(0, 1, 3), (0, 4, 6), (1, 0, 1)]


def test_kept_parts_leave_the_specks_out_but_never_the_largest_part():
    mask = np.zeros((100, 100), dtype=bool)
    mask[0:20, 0:20] = True
    mask[50:60, 50:60] = True
    mask[99, 99] = True  # 1 pixel of 10 000: a speck
    assert [int(part.sum()) for part in kept_parts(mask)] == [400, 100]
    lone = np.zeros((100, 100), dtype=bool)
    lone[5, 5] = True
    assert [int(part.sum()) for part in kept_parts(lone)] == [1]
    assert kept_parts(np.zeros((3, 3), dtype=bool)) == []
