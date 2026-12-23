"""Tests of ml.measure.multi_measure."""

import numpy as np
import pytest

from continuous_learning.ml.measure.multi_measure import average_precision, multi_measure


def test_each_class_is_counted_and_the_averages_follow():
    truth = np.array([[True, False]] * 10 + [[False, True]] * 10 + [[True, True]] * 2)
    answers = truth.copy()
    answers[0, 1] = True  # one extra b
    answers[10, 1] = False  # one missed b
    found = multi_measure(("a", "b"), truth, answers, truth.astype(float))
    first, second = found["classes"]
    assert (first["tp"], first["fp"], first["fn"], first["f1"]) == (12, 0, 0, 1.0)
    assert (second["n"], second["tp"], second["fp"], second["fn"]) == (12, 11, 1, 1)
    assert found["status"] == "measured" and found["multi_label"] is True
    assert found["micro_f1"] == pytest.approx(2 * 23 / (2 * 23 + 2))
    assert found["macro_f1"] == pytest.approx((1.0 + 22 / 24) / 2)
    assert found["subset_accuracy"] == pytest.approx(20 / 22)
    assert found["hamming_loss"] == pytest.approx(2 / 44)
    assert found["mean_ap"] == 1.0


def test_a_class_below_the_floor_withholds_the_averages_and_nothing_kept_says_so():
    truth = np.array([[True, False]] * 12 + [[False, True]] * 3)
    found = multi_measure(("a", "b"), truth, truth, truth.astype(float))
    assert found["status"] == "not_enough_data" and "micro_f1" not in found
    assert [row["enough"] for row in found["classes"]] == [True, False]
    empty = np.zeros((0, 2), bool)
    assert multi_measure(("a", "b"), empty, empty, empty.astype(float))["status"] == "none"


def test_average_precision_ranks_by_probability():
    assert average_precision(np.array([True, False, True]), np.array([0.9, 0.8, 0.1])) == pytest.approx(
        (1 + 2 / 3) / 2
    )
    assert average_precision(np.zeros(2, bool), np.zeros(2)) is None


def test_average_precision_does_not_depend_on_the_order_of_equal_probabilities():
    truth, probability = np.array([True, False, True, False]), np.full(4, 0.5)
    assert average_precision(truth, probability) == pytest.approx(0.5)
    assert average_precision(truth[::-1], probability) == pytest.approx(0.5)
    mixed = np.array([False, True, False, True])
    assert average_precision(mixed, np.array([0.9, 0.9, 0.1, 0.1])) == pytest.approx(0.5)
