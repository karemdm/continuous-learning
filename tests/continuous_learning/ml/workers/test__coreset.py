"""The greedy coreset of the PatchCore worker: how many rows, which rows."""

import numpy as np

from continuous_learning.ml.workers import _coreset


def test_target_count_is_the_ratio_with_a_floor_and_the_bank_as_ceiling():
    assert _coreset.target_count(100_000, 0.1) == 10_000
    assert _coreset.target_count(5_000, 0.1) == _coreset.MIN_ROWS
    assert _coreset.target_count(300, 0.1) == 300
    assert _coreset.target_count(2_000, 5.0) == 2_000
    assert _coreset.target_count(2_000, -1.0) == _coreset.MIN_ROWS


def test_a_coreset_as_large_as_the_bank_keeps_every_row_in_order():
    features = np.random.default_rng(0).standard_normal((10, 4)).astype(np.float32)
    assert _coreset.greedy_coreset(features, 10).tolist() == list(range(10))
    assert _coreset.greedy_coreset(features, 50).tolist() == list(range(10))


def test_the_coreset_covers_every_cluster_and_is_repeatable():
    generator = np.random.default_rng(1)
    centres = np.array([[0.0] * 200, [10.0] * 200, [-10.0] * 200], dtype=np.float32)
    features = np.concatenate([centre + 0.01 * generator.standard_normal((50, 200)) for centre in centres])
    chosen = _coreset.greedy_coreset(features.astype(np.float32), 3, seed=4)
    assert len(set(chosen.tolist())) == 3
    assert sorted(int(index) // 50 for index in chosen) == [0, 1, 2]
    assert np.array_equal(chosen, _coreset.greedy_coreset(features.astype(np.float32), 3, seed=4))


def test_narrow_features_are_not_projected():
    features = np.array([[0.0, 0.0], [0.1, 0.0], [5.0, 5.0]], dtype=np.float32)
    chosen = _coreset.greedy_coreset(features, 2, seed=0)
    assert 2 in chosen.tolist() and chosen.dtype == np.int64
