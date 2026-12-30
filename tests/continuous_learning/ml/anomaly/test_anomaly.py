"""Threshold, levels and measure of the anomaly type."""

import numpy as np
import pytest

from continuous_learning.labeling.classes.review import LIKELY, UNCERTAIN
from continuous_learning.ml.anomaly import anomaly
from continuous_learning.ml.embeddings.heads import (
    LIKELY_MIN_ANSWERS,
    LIKELY_OK,
    LIKELY_PRECISION,
    LIKELY_TOO_FEW,
    LIKELY_UNREACHABLE,
    wilson_lower,
)
from continuous_learning.ml.measure.measure import MEASURED, NO_REFERENCE, NOT_ENOUGH_DATA

NORMAL_SCORES = np.linspace(0.1, 0.2, 40)  # threshold 0.195 * 1.1, median 0.15


def least_count_all_right() -> int:
    """The fewest answers, all right, whose Wilson lower bound reaches the precision of Likely."""
    counts = np.arange(LIKELY_MIN_ANSWERS, 1000, dtype=np.float64)
    return int(counts[np.flatnonzero(wilson_lower(counts, counts) >= LIKELY_PRECISION)[0]])


def holds(scores: np.ndarray, is_defect: np.ndarray, cut: float) -> bool:
    """Whether the answers from a cut up keep the guarantee of Likely abnormal, at the labelled mix."""
    kept = scores >= cut
    defects, normal = int(is_defect.sum()), int((1 - is_defect).sum())
    hits = np.array([float(is_defect[kept].sum())])
    wrong = np.array([float(kept.sum()) - hits[0]])
    bound = anomaly.expected_precision(hits, wrong, defects / (defects + normal), defects, normal)
    return kept.sum() >= LIKELY_MIN_ANSWERS and float(bound[0]) >= LIKELY_PRECISION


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
    defects = np.linspace(0.5, 0.9, 30)
    levels = anomaly.calibrate_levels(NORMAL_SCORES, defects)
    assert levels.threshold.value == pytest.approx(0.195 * 1.1)
    assert {key: levels.abnormal[key] for key in ("status", "answers", "precision")} == {
        "status": LIKELY_OK,
        "answers": 30,
        "precision": 1.0,
    }
    assert LIKELY_PRECISION <= levels.abnormal["expected"] < 1.0  # no wrong answer, but only 40 Normal images
    assert levels.likely_abnormal == pytest.approx(0.5)
    assert levels.normal["status"] == LIKELY_OK and levels.normal["answers"] == 40
    assert levels.likely_normal == pytest.approx(0.2)
    assert levels.defect_share == pytest.approx(30 / 70) and levels.share_from == anomaly.LABELLED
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
    missing = levels.missing_defect_images
    assert missing is not None and missing >= least_count_all_right()
    assert levels.normal["status"] == LIKELY_OK
    assert anomaly.level_of(0.9, levels) == (anomaly.ABNORMAL, UNCERTAIN)
    assert levels.to_json()["missing_images"] == {"defect": missing, "normal": None}
    enough = anomaly.calibrate_levels(NORMAL_SCORES, np.linspace(0.5, 0.8, missing))
    assert enough.abnormal["status"] == LIKELY_OK


def test_the_levels_a_card_stored_read_back_the_same_and_give_the_same_levels():
    for normal, defects in ((NORMAL_SCORES, np.linspace(0.5, 0.8, 40)), (NORMAL_SCORES, []), ([0.1] * 3, [])):
        levels = anomaly.calibrate_levels(normal, defects)
        read = anomaly.Levels.from_json(levels.to_json())
        assert read.to_json() == levels.to_json()
        for score in (0.0, 0.2, 0.45, 0.9):
            assert anomaly.level_of(score, read) == anomaly.level_of(score, levels)


def test_few_defect_images_say_how_many_more_are_missing():
    levels = anomaly.calibrate_levels(NORMAL_SCORES, [0.5, 0.6, 0.7, 0.8])
    assert levels.abnormal == {"status": LIKELY_TOO_FEW, "answers": 4, "precision": None}
    missing = levels.missing_defect_images
    assert missing is not None and missing >= least_count_all_right() - 4
    assert anomaly.level_of(0.8, levels) == (anomaly.ABNORMAL, UNCERTAIN)
    more = anomaly.calibrate_levels(NORMAL_SCORES, np.linspace(0.5, 0.8, 4 + missing))
    assert more.abnormal["status"] == LIKELY_OK
    fewer = anomaly.calibrate_levels(NORMAL_SCORES, np.linspace(0.5, 0.8, 4 + missing - 1))
    assert fewer.abnormal["status"] != LIKELY_OK


def test_seventeen_right_answers_of_seventeen_are_not_enough_for_likely():
    levels = anomaly.calibrate_levels(np.linspace(0.1, 0.2, 100), np.linspace(0.5, 0.8, 17))
    assert levels.abnormal["status"] == LIKELY_UNREACHABLE


def test_the_expected_share_of_defects_comes_from_the_images_to_predict():
    defects = np.linspace(0.5, 0.9, 30)
    predicted = np.concatenate([np.full(90, 0.15), np.full(10, 0.6)])
    threshold = 0.195 * 1.1
    share = anomaly.expected_defect_share(NORMAL_SCORES, defects, predicted, threshold)
    assert share == pytest.approx(0.1)
    assert anomaly.expected_defect_share(NORMAL_SCORES, defects, predicted[:9], threshold) is None
    assert anomaly.expected_defect_share(NORMAL_SCORES, np.zeros(0), predicted, threshold) is None
    assert anomaly.expected_defect_share(NORMAL_SCORES, np.full(5, 0.1), predicted, threshold) is None
    assert anomaly.expected_defect_share(NORMAL_SCORES, defects, np.full(20, 0.1), threshold) == 0.0


def test_fewer_defects_to_predict_make_likely_abnormal_harder_and_likely_normal_easier():
    defects = np.linspace(0.5, 0.9, 30)
    labelled = anomaly.calibrate_levels(NORMAL_SCORES, defects)
    assert labelled.abnormal["status"] == LIKELY_OK
    rare = anomaly.calibrate_levels(NORMAL_SCORES, defects, np.concatenate([np.full(195, 0.15), [0.6] * 5]))
    assert rare.share_from == anomaly.PREDICTED and rare.defect_share == pytest.approx(0.025)
    assert rare.abnormal["status"] == LIKELY_UNREACHABLE and rare.likely_abnormal == float("inf")
    assert rare.normal["expected"] > labelled.normal["expected"]
    assert rare.to_json()["defect_share"] == {"value": 0.025, "from": anomaly.PREDICTED}
    assert labelled.to_json()["defect_share"] == {"value": round(30 / 70, 4), "from": anomaly.LABELLED}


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
    assert anomaly.missing_answers(np.array([0]), np.array([5]), 3, 40, None) is None  # none of it beyond
    two = anomaly.missing_answers(np.array([2]), np.array([0]), 2, 0, None)
    assert two == least_count_all_right() - 2  # nothing on the other side: the plain bound
    assert anomaly.missing_answers(np.zeros(0), np.zeros(0), 0, 0, None) == least_count_all_right()
    assert anomaly.missing_answers(np.array([2]), np.array([0]), 2, 40, 0.0) is None  # nothing of it expected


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


def pairwise_auroc(normal: np.ndarray, abnormal: np.ndarray) -> float:
    """Compare every defect score with every Normal score, the reference the ranks must match."""
    if not normal.size or not abnormal.size:
        return float("nan")
    above = (abnormal[:, None] > normal[None, :]).sum() + 0.5 * (abnormal[:, None] == normal[None, :]).sum()
    return float(above / (normal.size * abnormal.size))


def test_the_auroc_from_ranks_equals_every_pair_compared():
    generator = np.random.default_rng(7)
    for size in (1, 2, 5, 40, 301):
        normal = generator.integers(0, 6, size) / 4.0  # many ties
        abnormal = generator.normal(0.8, 0.6, size + 3).round(1)
        assert anomaly.auroc(normal, abnormal) == pairwise_auroc(normal, abnormal)
    odd_normal = np.array([np.nan, -np.inf, 0.0, 1.0, np.inf, -0.0])
    odd_abnormal = np.array([np.inf, np.nan, 0.0, 2.0, np.nan])
    assert anomaly.auroc(odd_normal, odd_abnormal) == pairwise_auroc(odd_normal, odd_abnormal)
    assert anomaly.auroc(odd_abnormal, odd_normal) == pairwise_auroc(odd_abnormal, odd_normal)


def test_the_bootstrap_from_ranks_equals_the_one_of_every_pair_compared(monkeypatch):
    generator = np.random.default_rng(2)
    flags = generator.random(120) < 0.4
    values = (generator.normal(0.2, 0.1, 120) + flags * 0.1).round(2)
    groups = [f"g{index // 3}" for index in range(120)]
    ranked = anomaly.bootstrap_auroc(values, flags, groups, 300, 5)
    monkeypatch.setattr(anomaly, "auroc", pairwise_auroc)
    assert anomaly.bootstrap_auroc(values, flags, groups, 300, 5) == ranked


def test_a_measure_is_kept_by_its_inputs_and_handed_out_as_a_copy(monkeypatch):
    scores = [0.1] * 12 + [0.9] * 12
    groups = [f"p{index}" for index in range(24)]
    first = anomaly.measure_auroc(scores, [False] * 12 + [True] * 12, groups, resamples=50, seed=9)
    first["auroc"]["value"] = -1.0
    monkeypatch.setattr(anomaly, "bootstrap_auroc", None)  # a second computation would fail
    again = anomaly.measure_auroc(scores, [False] * 12 + [True] * 12, groups, resamples=50, seed=9)
    assert again["auroc"]["value"] == 1.0
    assert anomaly.measure_key(np.array(scores), np.zeros(24, bool), groups, 50, 9) != anomaly.measure_key(
        np.array(scores), np.zeros(24, bool), groups, 50, 10
    )


def test_the_kept_measures_are_bounded(monkeypatch):
    monkeypatch.setattr(anomaly, "MEASURED_KEPT", 2)
    monkeypatch.setattr(anomaly, "_measured", anomaly.OrderedDict())
    for seed in range(4):
        anomaly.measure_auroc([0.1, 0.9], [False, True], ["a", "b"], seed=seed)
    assert len(anomaly._measured) == 2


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


def test_a_perfect_separation_has_the_wilson_interval_of_the_smaller_side():
    # 30 Normal images in 15 parts score below 20 defect images in 10 parts: AUROC 1 in every draw
    scores = [0.1] * 30 + [0.9] * 20
    groups = [f"n{index // 2}" for index in range(30)] + [f"d{index // 2}" for index in range(20)]
    measured = anomaly.measure_auroc(scores, [False] * 30 + [True] * 20, groups)
    assert measured["groups"] == 25
    assert measured["auroc"] == {"value": 1.0, "low": 0.7225, "high": 1.0, "bound": "wilson"}


def test_the_card_says_when_the_labelled_normal_and_defect_scores_overlap():
    normal = np.array([0.10, 0.20, 0.30, 0.40, 0.50, 0.15])
    mixed = np.array([0.12, 0.35, 0.18, 0.45, 0.25])  # defects inside the Normal range
    apart = np.array([0.8, 0.9, 1.0])
    assert anomaly.separation(normal, mixed)["status"] == anomaly.OVERLAP
    assert anomaly.separation(normal, apart) == {"status": anomaly.SEPARATED, "auroc": 1.0}
    assert anomaly.separation(normal, apart[:2]) == {"status": anomaly.TOO_FEW_LABELS, "auroc": None}
    assert anomaly.separation(normal[:2], apart) == {"status": anomaly.TOO_FEW_LABELS, "auroc": None}
    stored = anomaly.calibrate_levels(normal, mixed).to_json()["separation"]
    assert stored["status"] == anomaly.OVERLAP and stored["auroc"] < anomaly.OVERLAP_AUROC
    assert anomaly.calibrate_levels(normal[:4], apart).to_json()["separation"]["status"] == anomaly.SEPARATED


def test_a_chosen_threshold_replaces_the_one_auto_only_when_there_is_one():
    chosen = anomaly.calibrate_levels(NORMAL_SCORES, [0.9] * 20, chosen=0.05)
    assert chosen.threshold.value == 0.05
    assert chosen.threshold.median == anomaly.calibrate_levels(NORMAL_SCORES, [0.9] * 20).threshold.median
    assert anomaly.calibrate_levels([0.1, 0.2], [0.9], chosen=0.05).threshold.value is None


def test_the_images_kept_to_measure_join_the_examples_of_their_side_for_the_levels():
    # a folder imported with its classes: 10 Normal examples, every defect image kept to measure
    examples = np.linspace(0.1, 0.2, 10)
    alone = anomaly.calibrate_levels(examples, [])
    assert alone.normal["status"] != LIKELY_OK and alone.abnormal["status"] == anomaly.NO_DEFECT
    kept_normal, kept_defect = np.linspace(0.05, 0.2, 120), np.linspace(0.5, 0.9, 30)
    levels = anomaly.calibrate_levels(examples, [], measured=(kept_normal, kept_defect))
    assert levels.threshold == alone.threshold  # the threshold stays on the Normal examples
    assert levels.normal["status"] == levels.abnormal["status"] == LIKELY_OK
    assert anomaly.level_of(0.1, levels) == (anomaly.NORMAL, LIKELY)
    assert levels.measured == 150 and anomaly.Levels.from_json(levels.to_json()).measured == 150


def test_the_measured_scores_split_by_the_reference_class():
    scores = {"a": 0.1, "b": 0.8, "c": 0.2}
    reference = {"a": "normal", "b": "scratch", "c": "normal", "d": "scratch"}
    assert anomaly.measured_sides((scores, reference), "normal") == ([0.1, 0.2], [0.8])
