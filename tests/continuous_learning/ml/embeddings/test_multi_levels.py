"""Tests of ml.embeddings.multi_levels."""

import numpy as np
import pytest

from continuous_learning.ml.embeddings.heads import LIKELY_MIN_SUPPORT
from continuous_learning.ml.embeddings.multi_levels import (
    MEASURE,
    SUPPORT,
    Answered,
    choose_likely,
    likely_cut,
    sureness,
)


def answered(count, squeeze=1.0, wrong=0, seed=0):
    """Two classes, the probabilities near 0.3 (the thresholds come out low), ``wrong`` images flipped."""
    rng = np.random.default_rng(seed)
    truth = rng.random((count, 2)) < 0.4
    spread = squeeze * rng.uniform(0.05, 0.25, size=(count, 2))
    probability = np.where(truth, 0.3 + spread, 0.3 - spread)
    probability[:wrong] = np.where(truth[:wrong], 0.05, 0.6)
    return Answered(truth, probability, [str(n) for n in range(count)])


def test_sureness_is_a_share_of_the_room_on_each_side_of_the_threshold():
    probability = np.array([[0.6, 0.05], [0.25, 0.9], [0.5, 0.5]])
    sure = sureness(probability, np.array([0.2, 0.1]))
    assert sure == pytest.approx([0.5, 0.0625, 0.375])  # the smallest share over the classes
    assert sureness(np.zeros((2, 0)), np.zeros(0)).tolist() == [1.0, 1.0]


def test_the_cut_follows_the_wilson_rule_of_one_class_per_image():
    sure = np.linspace(1.0, 0.0, 60)
    right = np.ones(60, dtype=bool)
    assert likely_cut(sure, right) == pytest.approx(0.0)  # all right: every answer is Likely
    right[30:] = False
    cut = likely_cut(sure, right)
    assert cut is not None and sure[29] >= cut > sure[40]
    assert likely_cut(sure[:20], np.ones(20, dtype=bool)) is None  # too few to back a level


def test_squeezed_probabilities_still_give_likely_answers_with_low_thresholds():
    cut, found = choose_likely(answered(200, squeeze=0.3), answered(10), np.array([0.5, 0.5]))
    assert cut is not None and found["status"] == "calibrated" and found["source"] == MEASURE
    assert found["n"] == 200 and found["likely"] > 0 and found["right"] <= found["likely"]


def test_too_few_images_kept_to_measure_fall_back_on_the_examples():
    few = answered(LIKELY_MIN_SUPPORT - 1, seed=1)
    cut, found = choose_likely(few, answered(120, seed=2), np.array([0.5, 0.5]))
    assert cut is not None and found["source"] == SUPPORT and found["n"] == 120
    cut, found = choose_likely(few, answered(5), np.array([0.5, 0.5]))
    assert cut is None and found["likely"] == 0
    assert (found["status"], found["source"]) == ("too_few_examples", None)


def test_wrong_answers_at_the_top_leave_nothing_likely():
    pool = answered(60, wrong=0)
    flipped = Answered(~pool.truth, pool.probability, pool.groups)  # every set is wrong
    cut, found = choose_likely(flipped, answered(5), np.array([0.5, 0.5]))
    assert cut is None and (found["status"], found["from"], found["likely"]) == ("unreachable", None, 0)
