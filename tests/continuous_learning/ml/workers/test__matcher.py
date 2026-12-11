"""Matcher in NumPy: assignment, matching both ways, centres, prompts, scores and merge."""

import itertools

import numpy as np

from continuous_learning.ml.workers import _gfsam, _matcher


def tokens_of(labels: np.ndarray) -> np.ndarray:
    """Patch tokens that are one direction per label, with a little seeded noise."""
    noise = np.random.default_rng(0).normal(0, 0.01, (*labels.shape, 4))
    return (np.eye(4)[labels] + noise).astype(np.float32)


def square_labels(side: int, x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
    labels = np.zeros((side, side), dtype=np.int64)
    labels[y0:y1, x0:x1] = 1
    return labels


def square_decode(prompts: np.ndarray) -> np.ndarray:
    """A SAM that cuts the lower right square when every point is inside it, else the whole image."""
    masks = np.ones((len(prompts), _gfsam.WORK, _gfsam.WORK), dtype=bool)
    half = _gfsam.WORK // 2
    for mask, points in zip(masks, prompts, strict=True):
        if (points >= 0.5).all():
            mask[:] = False
            mask[half:, half:] = True
    return masks


def brute_force(scores: np.ndarray) -> float:
    rows, cols = scores.shape
    totals = (
        sum(scores[row, col] for row, col in enumerate(chosen))
        for chosen in itertools.permutations(range(cols), rows)
    )
    return float(max(totals))


def no_module(name: str):
    raise ImportError(name)


def test_the_numpy_hungarian_finds_the_best_assignment_both_shapes(monkeypatch):
    rng = np.random.default_rng(1)
    for shape in ((4, 6), (5, 5), (6, 4)):
        scores = rng.random(shape)
        with monkeypatch.context() as patched:
            patched.setattr(_matcher.importlib, "import_module", no_module)
            rows, cols = _matcher.assign(scores)
        assert len(set(cols.tolist())) == len(cols) == min(shape) and list(rows) == sorted(rows)
        best = brute_force(scores) if shape[0] <= shape[1] else brute_force(scores.T)
        assert abs(float(scores[rows, cols].sum()) - best) < 1e-9


def test_the_sinkhorn_distance_is_small_for_equal_sets_and_large_for_far_ones():
    near = _matcher.sinkhorn_emd(np.where(np.eye(5, dtype=bool), 0.0, 1.0))
    far = _matcher.sinkhorn_emd(np.ones((5, 7)))
    assert near < 0.05 and abs(far - 1.0) < 1e-6


def test_kmeans_gives_one_centre_per_group_of_points():
    rng = np.random.default_rng(0)
    groups = [
        np.asarray(centre) + rng.normal(0, 0.01, (10, 2)) for centre in ((0.1, 0.1), (0.9, 0.1), (0.5, 0.9))
    ]
    centres = _matcher.kmeans_pp(np.concatenate(groups), 3, np.random.default_rng(4))
    found = sorted(tuple(np.round(centre, 1)) for centre in centres)
    assert found == [(0.1, 0.1), (0.5, 0.9), (0.9, 0.1)]


def test_the_prompts_are_every_set_of_four_to_six_centres_or_random_sets_beyond_eight():
    rng = np.random.default_rng(0)
    sets = _matcher.prompt_sets(np.random.default_rng(1).random((6, 2)), rng)
    assert [prompts.shape for prompts in sets] == [(15, 4, 2), (6, 5, 2), (1, 6, 2)]
    many = _matcher.prompt_sets(np.random.default_rng(1).random((10, 2)), rng)
    assert [prompts.shape for prompts in many] == [(30, 4, 2), (30, 5, 2), (30, 6, 2)]
    few = _matcher.prompt_sets(np.random.default_rng(1).random((2, 2)), rng)
    assert [prompts.shape for prompts in few] == [(1, 2, 2)]


def test_matching_keeps_the_query_patches_that_come_back_inside_the_mask():
    shot = tokens_of(square_labels(8, 0, 0, 3, 3)).reshape(-1, 4)
    query = tokens_of(square_labels(8, 5, 5, 8, 8)).reshape(-1, 4)
    similarity = _gfsam.unit(shot) @ _gfsam.unit(query).T
    inside = square_labels(8, 0, 0, 3, 3).reshape(-1) > 0
    matched = _matcher.matched_patches(similarity, inside)
    assert set(matched.tolist()) == set(np.flatnonzero(square_labels(8, 5, 5, 8, 8).reshape(-1)).tolist())
    assert not _matcher.matched_patches(similarity, np.zeros_like(inside)).size


def test_the_merge_joins_the_masks_near_the_best_only():
    masks = np.zeros((3, 4, 4), dtype=bool)
    masks[0, 0], masks[1, 1], masks[2, 2] = True, True, True
    region, score = _matcher.merge(masks, np.asarray([0.9, 0.8, 0.3]), _matcher.Settings())
    assert region[:2].all() and not region[2:].any()
    assert abs(float(score[0, 0]) - 0.9) < 1e-6 and abs(float(score[1, 0]) - 0.8) < 1e-6
    one, _ = _matcher.merge(masks, np.asarray([0.9, 0.8, 0.3]), _matcher.Settings(merge=1))
    assert one[0].all() and not one[1:].any()


def test_the_region_of_a_query_is_the_mask_of_the_prompts_inside_the_matches():
    shot = tokens_of(square_labels(16, 0, 0, 8, 8))
    query = tokens_of(square_labels(16, 8, 8, 16, 16))
    weight = square_labels(16, 0, 0, 8, 8).astype(np.float32)
    found = _matcher.segment(
        query, [shot], [weight], square_decode, np.random.default_rng(0), _matcher.Settings()
    )
    truth = np.zeros((_gfsam.WORK, _gfsam.WORK), dtype=bool)
    truth[128:, 128:] = True
    assert found.points == 70 + 56 + 28 and np.array_equal(found.mask, truth)
    assert float(found.score[truth].min()) > 0.5 and not found.score[~truth].any()
    assert float(found.prior[200, 200]) > float(found.prior[20, 20])


def test_a_shot_without_mask_gives_an_empty_region():
    shot = tokens_of(square_labels(8, 0, 0, 4, 4))
    found = _matcher.segment(
        shot,
        [shot],
        [np.zeros((8, 8), np.float32)],
        square_decode,
        np.random.default_rng(0),
        _matcher.Settings(),
    )
    assert found.points == 0 and not found.mask.any()
