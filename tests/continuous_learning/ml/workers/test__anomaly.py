"""The scoring of the patch k-NN anomaly worker: k-NN merge, top-1% aggregation and the foreground mask."""

import numpy as np
import pytest

from continuous_learning.ml.workers import _anomaly


def test_merge_top_keeps_the_largest_across_chunks():
    best = np.zeros((2, 0), dtype=np.float32)
    best = _anomaly.merge_top(best, np.array([[0.1, 0.9], [0.5, 0.2]], dtype=np.float32), 2)
    best = _anomaly.merge_top(best, np.array([[0.95, 0.0], [0.1, 0.6]], dtype=np.float32), 2)
    assert np.allclose(np.sort(best, axis=1), [[0.9, 0.95], [0.5, 0.6]])


def test_merge_top_keeps_everything_while_fewer_than_k():
    best = _anomaly.merge_top(np.zeros((1, 0), dtype=np.float32), np.array([[0.3]], dtype=np.float32), 3)
    assert best.shape == (1, 1)


def test_patch_scores_are_the_mean_cosine_distance_clipped_at_zero():
    scores = _anomaly.patch_scores(np.array([[1.0, 0.8], [1.0001, 1.0001]], dtype=np.float32))
    assert scores.tolist() == pytest.approx([0.1, 0.0], abs=1e-6)
    assert scores.dtype == np.float32


def test_image_score_is_the_mean_of_the_top_one_percent():
    scores = np.zeros(1000, dtype=np.float32)
    scores[:10] = 1.0
    scores[10] = 0.5
    assert _anomaly.image_score(scores) == pytest.approx(1.0)
    assert _anomaly.image_score(np.array([0.2, 0.4], dtype=np.float32)) == pytest.approx(0.4)


def test_image_score_counts_only_the_masked_patches():
    scores = np.array([[0.9, 0.1], [0.2, 0.3]], dtype=np.float32)
    mask = np.array([[False, True], [True, True]])
    assert _anomaly.image_score(scores, mask) == pytest.approx(0.3)
    assert _anomaly.image_score(scores, np.zeros_like(mask)) == pytest.approx(0.9)  # an empty mask keeps all


def test_dilate_and_erode_grow_and_shrink_by_one_cell():
    mask = np.zeros((5, 5), dtype=bool)
    mask[2, 2] = True
    grown = _anomaly.dilate(mask)
    assert int(grown.sum()) == 9
    assert _anomaly.erode(grown).tolist() == mask.tolist()


def test_border_and_centre():
    assert int(_anomaly.border((4, 4)).sum()) == 12
    centre = _anomaly.centre((8, 8))
    assert centre[2:6, 2:6].all() and int(centre.sum()) == 16
    assert _anomaly.centre((1, 1)).all()


def object_tokens(shape=(12, 12), dim=8, seed=0):
    """Tokens of a bright square object on a background: two clusters, the object in the middle."""
    generator = np.random.default_rng(seed)
    inside = np.zeros(shape, dtype=bool)
    inside[3:9, 3:9] = True
    tokens = np.where(inside.reshape(-1, 1), 1.0, -1.0) * np.eye(dim)[0]
    tokens = tokens + 0.05 * generator.standard_normal((inside.size, dim))
    return (tokens / np.linalg.norm(tokens, axis=1, keepdims=True)).astype(np.float32), inside


def test_foreground_mask_finds_the_object_whatever_the_sign():
    tokens, inside = object_tokens()
    for sign in (1.0, -1.0):
        mask = _anomaly.foreground_mask(tokens * sign, inside.shape)
        assert mask[inside].all()
        assert not mask[_anomaly.border(inside.shape)].any()


def test_mask_shares_and_use_mask():
    tokens, inside = object_tokens()
    shares = _anomaly.mask_shares(_anomaly.foreground_mask(tokens, inside.shape))
    assert shares[0] == pytest.approx(1.0)
    assert shares[1] < _anomaly.KEPT_MAX
    assert _anomaly.use_mask("auto", [shares])
    assert not _anomaly.use_mask("auto", [(0.5, 0.5)])  # a texture: the mask splits it at random
    assert not _anomaly.use_mask("auto", [])
    assert _anomaly.use_mask("on", [(0.5, 0.5)])
    assert not _anomaly.use_mask("off", [shares])
