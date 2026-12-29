import numpy as np
import pytest

from continuous_learning.ml.workers import _sam_masks as sm


def test_the_grid_is_regular_and_inside_the_image():
    points = sm.grid_points(4, 40, 80)
    assert points.shape == (16, 2)
    assert points[0].tolist() == [10.0, 5.0] and points[-1].tolist() == [70.0, 35.0]
    with pytest.raises(ValueError):
        sm.grid_points(0, 10, 10)


def test_stability_is_one_for_a_sharp_mask_and_lower_for_a_soft_one():
    sharp = np.full((1, 4, 4), -9.0, dtype=np.float32)
    sharp[0, :2] = 9.0
    soft = np.zeros((1, 4, 4), dtype=np.float32)
    soft[0, :2] = 0.5
    assert sm.stability_score(sharp)[0] == 1.0
    assert sm.stability_score(soft)[0] == 0.0
    assert sm.stability_score(np.full((1, 2, 2), -5.0, dtype=np.float32))[0] == 1.0


def test_box_and_upscale():
    mask = np.zeros((6, 8), dtype=bool)
    mask[2:4, 3:7] = True
    assert sm.mask_box(mask) == [3, 2, 7, 4] and sm.mask_box(np.zeros((3, 3), dtype=bool)) == [0, 0, 0, 0]
    low = np.full((4, 4), -1.0, dtype=np.float32)
    low[:, :2] = 1.0
    big = sm.upscale(low, 8, 16)
    assert big.shape == (8, 16) and big[:, 0].all() and not big[:, -1].any()


def test_suppress_keeps_the_best_of_two_overlapping_masks_and_ties_go_to_the_lower_index():
    masks = np.zeros((3, 4, 4), dtype=bool)
    masks[0, :2] = True
    masks[1, :2] = True
    masks[2, 3] = True
    assert sm.suppress(masks, np.asarray([0.5, 0.9, 0.5]), 0.7) == [1, 2]
    assert sm.suppress(masks, np.asarray([0.9, 0.9, 0.9]), 0.7) == [0, 2]


def two_regions(points):
    """Logits of a left and a right half: a point on one side gives that half, in three equal copies."""
    out = np.full((len(points), 3, 8, 8), -9.0, dtype=np.float32)
    for index, (x, _) in enumerate(points):
        if x < 50:
            out[index, :, :, :4] = 9.0
        else:
            out[index, :, :, 4:] = 9.0
    return out, np.full((len(points), 3), 0.95, dtype=np.float32)


def unsure(points):
    return two_regions(points)[0], np.full((len(points), 3), 0.1, dtype=np.float32)


def test_generate_gives_each_object_once_and_the_same_masks_every_run():
    first = sm.generate(two_regions, 20, 100, points_per_side=4, chunk=3)
    again = sm.generate(two_regions, 20, 100, points_per_side=4, chunk=3)
    assert first["masks"].shape == (2, 20, 100)
    assert sorted(first["boxes"][:, 0].tolist()) == [0, 50]
    assert first["areas"].tolist() == [1000, 1000]
    assert all(np.array_equal(first[name], again[name]) for name in first)


def test_generate_keeps_the_masks_at_the_working_size_and_scales_the_boxes_to_the_image():
    full = sm.generate(two_regions, 20, 100, points_per_side=4)
    small = sm.generate(two_regions, 20, 100, points_per_side=4, max_side=50)
    assert small["masks"].shape == (2, 10, 50)
    assert small["boxes"].tolist() == full["boxes"].tolist() and small["areas"].tolist() == [1000, 1000]
    assert sm.generate(unsure, 20, 100, points_per_side=2, max_side=50)["masks"].shape == (0, 10, 50)


def test_the_working_size_never_grows_the_image_and_a_box_scales_outward():
    assert sm.working_size(3840, 5120, 1024) == (768, 1024) and sm.working_size(480, 640, 1024) == (480, 640)
    assert sm.working_size(480, 640, None) == (480, 640)
    assert sm.scaled_box([1, 1, 3, 3], (4, 4), (10, 10)) == [2, 2, 8, 8]
    assert sm.scaled_box([0, 0, 4, 4], (3, 3), (10, 10)) == [0, 0, 10, 10]  # never past the image


def test_generate_filters_by_predicted_iou_and_handles_a_cancel():
    assert sm.generate(unsure, 10, 10, points_per_side=2)["masks"].shape == (0, 10, 10)
    seen = []
    stopped = sm.generate(
        two_regions, 10, 10, points_per_side=2, cancelled=lambda: True, progress=lambda *a: seen.append(a)
    )
    assert stopped["masks"].shape[0] == 0 and seen == []
    progress = []
    sm.generate(
        two_regions,
        10,
        10,
        points_per_side=2,
        chunk=2,
        progress=lambda done, total: progress.append((done, total)),
    )
    assert progress == [(2, 4), (4, 4)]
