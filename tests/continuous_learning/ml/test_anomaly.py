"""Threshold, levels and measure of the anomaly type."""

import numpy as np
import pytest

from continuous_learning.ml import anomaly
from continuous_learning.ml.heads import (
    LIKELY,
    LIKELY_MIN_ANSWERS,
    LIKELY_OK,
    LIKELY_PRECISION,
    LIKELY_TOO_FEW,
    LIKELY_UNREACHABLE,
    UNCERTAIN,
    wilson_lower,
)
from continuous_learning.ml.measure import MEASURED, NO_REFERENCE, NOT_ENOUGH_DATA

NORMAL_SCORES = np.linspace(0.1, 0.2, 40)  # threshold 0.195 * 1.1, median 0.15


def least_count_all_right() -> int:
    """The fewest answers, all right, whose Wilson lower bound reaches the precision of Likely."""
    counts = np.arange(LIKELY_MIN_ANSWERS, 1000, dtype=np.float64)
    return int(counts[np.flatnonzero(wilson_lower(counts, counts) >= LIKELY_PRECISION)[0]])


def holds(scores: np.ndarray, is_defect: np.ndarray, cut: float) -> bool:
    """Whether the answers from a cut up keep the guarantee of Likely abnormal."""
    kept = scores >= cut
    count = float(kept.sum())
    bound = float(wilson_lower(np.array(float(is_defect[kept].sum())), np.array(max(count, 1.0))))
    return count >= LIKELY_MIN_ANSWERS and bound >= LIKELY_PRECISION


def test_no_threshold_below_five_normal_scores():
    levels = anomaly.calibrate_levels([0.1, 0.2, 0.3, float("nan"), 0.4], [0.9] * 20)
    assert levels.threshold.value is None and levels.threshold.normal_images == 4
    assert levels.abnormal["status"] == levels.normal["status"] == anomaly.NO_THRESHOLD
    assert levels.missing_normal_images == 1 and levels.missing_defect_images is None
    assert anomaly.level_of(0.9, levels) == (anomaly.NORMAL, UNCERTAIN)
    card = levels.to_json()
    assert card["threshold"] is None and card["likely_abnormal"] is None and card["likely_normal"] is None


def test_threshold_is_the_95th_percentile_times_the_headroom():
    scores = np.linspace(0.1, 0.2, 21)
    threshold = anomaly.choose_threshold(scores)
    assert threshold.value == pytest.approx(float(np.quantile(scores, 0.95)) * 1.1)
    assert threshold.median == pytest.approx(0.15)
    assert threshold.normal_images == 21


def test_both_sides_calibrated_when_defects_score_above_every_normal_image():
    defects = np.linspace(0.5, 0.9, 20)
    levels = anomaly.calibrate_levels(NORMAL_SCORES, defects)
    assert levels.threshold.value == pytest.approx(0.195 * 1.1)
    assert levels.abnormal == {"status": LIKELY_OK, "answers": 20, "precision": 1.0}
    assert levels.likely_abnormal == pytest.approx(0.5)
    assert levels.normal == {"status": LIKELY_OK, "answers": 40, "precision": 1.0}
    assert levels.likely_normal == pytest.approx(0.2)
    assert levels.missing_defect_images is None and levels.missing_normal_images is None
    assert anomaly.level_of(0.1, levels) == (anomaly.NORMAL, LIKELY)
    assert anomaly.level_of(0.21, levels) == (anomaly.NORMAL, UNCERTAIN)
    at_threshold = levels.threshold.value
    assert at_threshold is not None
    assert anomaly.level_of(at_threshold, levels) == (anomaly.NORMAL, UNCERTAIN)  # the normal side
    assert anomaly.level_of(0.3, levels) == (anomaly.ABNORMAL, UNCERTAIN)
    assert anomaly.level_of(0.5, levels) == (anomaly.ABNORMAL, LIKELY)


def test_the_cut_of_likely_abnormal_is_the_lowest_score_that_keeps_the_guarantee():
    generator = np.random.default_rng(7)
    normal = generator.normal(0.2, 0.03, 200)
    defects = generator.normal(0.3, 0.06, 80)
    levels = anomaly.calibrate_levels(normal, defects)
    assert levels.abnormal["status"] == LIKELY_OK
    threshold = levels.threshold.value
    assert threshold is not None and levels.likely_abnormal > threshold
    scores = np.concatenate([normal, defects])
    is_defect = np.concatenate([np.zeros(200), np.ones(80)])

    assert holds(scores, is_defect, levels.likely_abnormal)
    lower = scores[(scores > threshold) & (scores < levels.likely_abnormal)]
    assert not any(holds(scores, is_defect, float(cut)) for cut in lower)
    assert levels.normal["status"] == LIKELY_OK and levels.likely_normal <= threshold
    kept = scores <= levels.likely_normal
    share = wilson_lower(np.array(float((1 - is_defect[kept]).sum())), np.array(float(kept.sum())))
    assert float(share) >= LIKELY_PRECISION


def test_no_defect_image_means_no_likely_abnormal_and_a_hint():
    levels = anomaly.calibrate_levels(NORMAL_SCORES, [])
    assert levels.abnormal["status"] == anomaly.NO_DEFECT and levels.likely_abnormal == float("inf")
    assert levels.missing_defect_images == least_count_all_right()
    assert levels.normal["status"] == LIKELY_OK
    assert anomaly.level_of(0.9, levels) == (anomaly.ABNORMAL, UNCERTAIN)
    assert levels.to_json()["missing_images"] == {"defect": least_count_all_right(), "normal": None}


def test_few_defect_images_say_how_many_more_are_missing():
    levels = anomaly.calibrate_levels(NORMAL_SCORES, [0.5, 0.6, 0.7, 0.8])
    assert levels.abnormal == {"status": LIKELY_TOO_FEW, "answers": 4, "precision": None}
    assert levels.missing_defect_images == least_count_all_right() - 4
    assert anomaly.level_of(0.8, levels) == (anomaly.ABNORMAL, UNCERTAIN)
    more = anomaly.calibrate_levels(NORMAL_SCORES, np.linspace(0.5, 0.8, least_count_all_right()))
    assert more.abnormal["status"] == LIKELY_OK


def test_mixed_scores_above_the_threshold_leave_abnormal_uncertain():
    normal = np.concatenate([np.linspace(0.1, 0.2, 95), [0.5] * 5])  # 5% outliers: threshold below them
    levels = anomaly.calibrate_levels(normal, [0.5] * 6 + [0.05] * 4)
    assert levels.threshold.value is not None and levels.threshold.value < 0.5
    assert levels.abnormal["status"] == LIKELY_UNREACHABLE and levels.likely_abnormal == float("inf")
    assert levels.missing_defect_images is not None and levels.missing_defect_images >= 1
    assert anomaly.level_of(0.5, levels) == (anomaly.ABNORMAL, UNCERTAIN)


def test_all_ties_give_no_likely_and_no_endless_hint():
    levels = anomaly.calibrate_levels([0.3] * 10, [0.3] * 10)
    assert levels.abnormal["status"] == LIKELY_TOO_FEW and levels.missing_defect_images is None
    assert levels.normal["status"] == LIKELY_UNREACHABLE
    assert anomaly.level_of(0.3, levels) == (anomaly.NORMAL, UNCERTAIN)


def test_missing_answers_edge_cases():
    assert anomaly.missing_answers(np.array([0]), np.array([5]), 3) is None  # none of the side beyond it
    assert anomaly.missing_answers(np.array([2]), np.array([0]), 2) == least_count_all_right() - 2
    assert anomaly.missing_answers(np.zeros(0), np.zeros(0), 0) == least_count_all_right()


def test_the_score_map_has_one_fixed_scale():
    threshold = anomaly.Threshold(value=0.3, median=0.2, normal_images=10)
    values = anomaly.map_values(np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.25]]), threshold)
    assert values == pytest.approx(np.array([[0.0, 0.0], [0.5, 1.0], [1.0, 0.25]]))
    assert not anomaly.map_values(np.array([0.9]), anomaly.Threshold(None, None, 3)).any()
    flat = anomaly.map_values(np.array([0.1, 0.3]), anomaly.Threshold(value=0.2, median=0.2, normal_images=5))
    assert flat.tolist() == [0.0, 1.0]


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
