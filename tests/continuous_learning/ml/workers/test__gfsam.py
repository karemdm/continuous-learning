"""GF-SAM in NumPy: priors, points, graph, growth, consistency and selection."""

import numpy as np

from continuous_learning.ml.workers import _gfsam


def tokens_of(labels: np.ndarray) -> np.ndarray:
    """Patch tokens that are one direction per label, with a little seeded noise."""
    noise = np.random.default_rng(0).normal(0, 0.01, (*labels.shape, 4))
    return (np.eye(4)[labels] + noise).astype(np.float32)


def square_labels(side: int, x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
    labels = np.zeros((side, side), dtype=np.int64)
    labels[y0:y1, x0:x1] = 1
    return labels


def square_decode(prompts: np.ndarray) -> np.ndarray:
    """A SAM that cuts the lower right square when the first point is inside it, else a dot."""
    masks = np.zeros((len(prompts), _gfsam.WORK, _gfsam.WORK), dtype=bool)
    lo, hi = _gfsam.WORK // 2, _gfsam.WORK
    for mask, points in zip(masks, prompts, strict=True):
        x, y = (points[0] * _gfsam.WORK).astype(int)
        if lo <= x < hi and lo <= y < hi:
            mask[lo:hi, lo:hi] = True
        else:
            mask[y, x] = True
    return masks


def test_the_region_of_a_query_is_the_mask_sam_cuts_at_the_points_like_the_shot():
    shot = tokens_of(square_labels(16, 0, 0, 8, 8))
    query = tokens_of(square_labels(16, 8, 8, 16, 16))
    weight = square_labels(16, 0, 0, 8, 8).astype(np.float32)
    found = _gfsam.segment(query, [shot], [weight], square_decode, 32)
    truth = np.zeros((_gfsam.WORK, _gfsam.WORK), dtype=bool)
    truth[128:, 128:] = True
    assert found.points == 32 and np.array_equal(found.mask, truth)
    assert float(found.score[truth].min()) > 0.5 and not found.score[~truth].any()
    assert float(found.prior[200, 200]) > float(found.prior[20, 20])


def test_a_flat_map_gives_no_point_and_an_empty_region():
    flat = np.ones((4, 4, 3), dtype=np.float32)
    found = _gfsam.segment(flat, [flat], [np.ones((4, 4), np.float32)], square_decode)
    assert found.points == 0 and not found.mask.any()


def test_points_follow_the_sum_of_the_map_with_at_least_one():
    selected = np.zeros((4, 4), dtype=np.float32)
    selected[1, 2] = 0.4
    assert _gfsam.find_points(selected, 10).tolist() == [[2, 1]]
    selected[:] = 0.5
    assert len(_gfsam.find_points(selected, 3)) == 3 and len(_gfsam.find_points(selected, 99)) == 8


def test_weak_components_join_either_direction():
    adjacent = np.zeros((4, 4), dtype=bool)
    adjacent[0, 2] = adjacent[3, 1] = True
    assert _gfsam.weak_components(adjacent).tolist() == [0, 1, 0, 1]


def test_growth_takes_masks_mostly_on_the_positive_side():
    grids = np.zeros((2, 2, 2), dtype=np.float32)
    grids[0, 0, :] = 1.0  # the positive row
    grids[1, 1, :] = 1.0  # the negative row
    mean_sq = np.asarray([[1.0, 1.0], [0.0, 0.0]], dtype=np.float32)
    joined, scores = _gfsam.grow(grids, np.asarray([0, 1]), mean_sq, np.full((2, 2), 0.5, np.float32))
    assert joined.tolist() == [1, 0] and scores.tolist() == [2.0, -2.0]


def test_without_a_positive_mask_the_best_waiting_cluster_is_kept():
    masks = np.zeros((2, 4, 4), dtype=bool)
    masks[0, 0] = masks[1, 3] = True
    region, score = _gfsam.choose(masks, np.asarray([2, 2]), np.asarray([0.1, 0.9]), np.ones((4, 4)))
    assert np.array_equal(region, masks[1]) and float(score[3].min()) == 1.0


def test_maps_move_between_grids():
    mask = np.zeros((8, 8), dtype=bool)
    mask[:4, :2] = True
    assert _gfsam.shares(mask, 4)[0].tolist() == [1.0, 0.0, 0.0, 0.0]
    assert _gfsam.centres(mask, 4)[:, 0].tolist() == [True, True, False, False]
    assert _gfsam.stretch(np.ones((2, 2), np.float32), 6).shape == (6, 6)
    assert float(_gfsam.scaled(np.asarray([2.0, 4.0])).max()) > 0.99
