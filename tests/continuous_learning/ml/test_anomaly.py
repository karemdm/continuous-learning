"""Threshold, levels and measure of the anomaly type."""

import numpy as np
import pytest

from continuous_learning.ml import anomaly
from continuous_learning.ml.heads import LIKELY, UNCERTAIN
from continuous_learning.ml.measure import MEASURED, NO_REFERENCE, NOT_ENOUGH_DATA


def test_no_threshold_below_five_normal_scores():
    threshold = anomaly.choose_threshold([0.1, 0.2, 0.3, float("nan"), 0.4])
    assert threshold.value is None and threshold.normal_images == 4
    assert anomaly.level_of(0.9, threshold) == (anomaly.NORMAL, UNCERTAIN)


def test_threshold_is_the_95th_percentile_times_the_headroom():
    scores = np.linspace(0.1, 0.2, 21)
    threshold = anomaly.choose_threshold(scores)
    assert threshold.value == pytest.approx(float(np.quantile(scores, 0.95)) * 1.1)
    assert threshold.median == pytest.approx(0.15)
    assert threshold.normal_images == 21


def test_levels_in_words_around_the_threshold():
    threshold = anomaly.Threshold(value=0.3, median=0.2, normal_images=10)
    assert anomaly.level_of(0.1, threshold) == (anomaly.NORMAL, LIKELY)
    assert anomaly.level_of(0.25, threshold) == (anomaly.NORMAL, UNCERTAIN)
    assert anomaly.level_of(0.35, threshold) == (anomaly.ABNORMAL, UNCERTAIN)
    assert anomaly.level_of(0.45, threshold) == (anomaly.ABNORMAL, LIKELY)


def test_auroc_counts_ties_as_half_and_empty_sides_as_nan():
    assert anomaly.auroc(np.array([0.1, 0.2]), np.array([0.3, 0.4])) == 1.0
    assert anomaly.auroc(np.array([0.3]), np.array([0.3])) == 0.5
    assert anomaly.auroc(np.array([0.5, 0.1]), np.array([0.3])) == 0.5
    assert np.isnan(anomaly.auroc(np.array([]), np.array([0.3])))


def test_measure_auroc_states():
    assert anomaly.measure_auroc([], [], [])["status"] == NO_REFERENCE
    few = anomaly.measure_auroc([0.1, 0.9], [False, True], ["a", "b"])
    assert few["status"] == NOT_ENOUGH_DATA and few["normal"] == 1 and few["abnormal"] == 1
    assert "auroc" not in few


def test_measure_auroc_gives_an_interval_from_the_group_bootstrap():
    generator = np.random.default_rng(1)
    normal = generator.normal(0.2, 0.05, 30)
    abnormal = generator.normal(0.35, 0.05, 20)
    scores = np.concatenate([normal, abnormal]).tolist()
    flags = [False] * 30 + [True] * 20
    groups = [f"g{index // 2}" for index in range(50)]
    measured = anomaly.measure_auroc(scores, flags, groups, resamples=200, seed=3)
    assert measured["status"] == MEASURED
    value = measured["auroc"]
    assert value["low"] <= value["value"] <= value["high"]
    assert value["value"] > 0.9
    assert measured["groups"] == 25
    assert measured == anomaly.measure_auroc(scores, flags, groups, resamples=200, seed=3)
