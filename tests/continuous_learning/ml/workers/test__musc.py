"""The mutual scoring of the MuSc worker."""

import numpy as np
import pytest

from continuous_learning.ml.workers import _musc


def unit(rows):
    return (rows / np.linalg.norm(rows, axis=1, keepdims=True)).astype(np.float32)


def test_closest_gives_the_distance_to_the_nearest_patch_of_each_other_image():
    query = unit(np.array([[1.0, 0.0], [0.0, 1.0]]))
    first = unit(np.array([[1.0, 0.0], [1.0, 0.1]]))
    second = unit(np.array([[0.0, 1.0], [0.0, 1.0]]))
    found = _musc.closest(query, np.concatenate([first, second]), 2)
    assert found.shape == (2, 2) and found.dtype == np.float32
    assert found[0, 0] == pytest.approx(0.0, abs=1e-6) and found[1, 1] == pytest.approx(0.0, abs=1e-6)
    assert found[0, 1] > 0.9 and found[1, 0] > 0.9


def test_mutual_averages_the_smallest_distances_and_always_takes_one_image():
    distances = np.array([[0.1, 0.9], [0.5, 0.9], [0.9, 0.9], [0.3, 0.9]], dtype=np.float32)
    assert _musc.mutual(distances, 0.5).tolist() == pytest.approx([0.2, 0.9])
    assert _musc.mutual(distances, 0.01).tolist() == pytest.approx([0.1, 0.9])
    assert _musc.mutual(distances[:1], 0.1).tolist() == pytest.approx([0.1, 0.9])


def test_the_image_score_is_the_mean_of_the_top_one_percent():
    heat = np.zeros(1000, dtype=np.float32)
    heat[:10] = 1.0
    assert _musc.image_score(heat) == pytest.approx(1.0)
    assert _musc.image_score(np.array([0.2, 0.4], dtype=np.float32)) == pytest.approx(0.4)


def pool(odd):
    generator = np.random.default_rng(0)
    base = unit(generator.standard_normal((16, 8)))
    rows = [base.copy() for _ in range(5)]
    rows.append(unit(generator.standard_normal((16, 8))) if odd else base.copy())
    return rows


def test_an_image_unlike_the_others_scores_higher_than_the_copies():
    rows = pool(odd=True)
    found = _musc.pool_scores(rows, [str(index) for index in range(6)], 0.3)
    scores = [_musc.image_score(item) for item in found]
    assert scores[5] > 0.2 and max(scores[:5]) < 1e-5


def test_images_of_the_same_group_are_never_compared_and_a_lone_group_scores_zero():
    rows = pool(odd=True)
    alone = _musc.pool_scores(rows, ["same"] * 6, 0.3)
    assert all(float(item.max()) == 0.0 for item in alone)
    grouped = _musc.pool_scores(rows, ["a", "a", "a", "a", "a", "b"], 0.3, targets=[5, 0])
    assert len(grouped) == 2 and float(grouped[0].max()) > 0.2  # the odd one has the others to compare with
