import numpy as np
import pytest

from continuous_learning.data.importing.reference_split import MEASURE_FLOOR
from continuous_learning.ml.anomaly.anomaly import FLOOR_PER_SIDE
from continuous_learning.ml.measure.measure import (
    FLOOR_PER_CLASS,
    MEASURED,
    NO_REFERENCE,
    NOT_ENOUGH_DATA,
    confusion_metrics,
    measure,
    wilson_interval,
)

# 20 images of "a" (18 right, 2 called "b") and 15 of "b" (14 right, 1 called "a")
TRUTH = ["a"] * 20 + ["b"] * 15
ANSWERED = ["a"] * 18 + ["b"] * 2 + ["b"] * 14 + ["a"]
LEVELS = ["likely"] * 30 + ["uncertain"] * 4 + ["dont_know"]
SINGLES = [str(number) for number in range(35)]


def test_the_metrics_are_computed_by_hand():
    result = measure(TRUTH, ANSWERED, LEVELS, SINGLES)
    assert result["status"] == MEASURED and result["n"] == 35
    assert result["accuracy"]["value"] == pytest.approx(32 / 35, abs=1e-4)
    # F1 of a = 2*18 / (2*18 + 1 + 2), of b = 2*14 / (2*14 + 2 + 1)
    assert result["macro_f1"]["value"] == pytest.approx((36 / 39 + 28 / 31) / 2, abs=1e-4)
    assert result["balanced_accuracy"]["value"] == pytest.approx((18 / 20 + 14 / 15) / 2, abs=1e-4)
    recall = {item["class"]: item["recall"]["value"] for item in result["classes"]}
    assert recall == {"a": 0.9, "b": pytest.approx(0.9333, abs=1e-4)}
    assert [item["n"] for item in result["classes"]] == [20, 15]


def test_the_interval_brackets_the_value_and_the_seed_makes_it_repeat():
    first = measure(TRUTH, ANSWERED, LEVELS, SINGLES)
    again = measure(TRUTH, ANSWERED, LEVELS, SINGLES)
    other = measure(TRUTH, ANSWERED, LEVELS, SINGLES, seed=5)
    assert first == again and first["seed"] == 0 and first["resamples"] == 1000
    for key in ("accuracy", "macro_f1", "balanced_accuracy"):
        low, value, high = (first[key][name] for name in ("low", "value", "high"))
        assert low <= value <= high and low < high
    assert other["accuracy"] != first["accuracy"]


def test_copies_of_one_picture_count_as_one_piece_of_evidence():
    one_group = measure(TRUTH, ANSWERED, LEVELS, ["g"] * 35)
    # every draw is the one group again, so the interval is the Wilson one of 32/35 on a single group
    assert one_group["accuracy"] == {"value": 0.9143, "low": 0.173, "high": 0.9982, "bound": "wilson"}
    blocks = measure(TRUTH, ANSWERED, LEVELS, [str(number // 12) for number in range(35)])
    singles = measure(TRUTH, ANSWERED, LEVELS, SINGLES)
    assert blocks["groups"] == 3 and singles["groups"] == 35
    assert blocks["accuracy"]["value"] == singles["accuracy"]["value"]
    assert (blocks["accuracy"]["low"], blocks["accuracy"]["high"]) != (
        singles["accuracy"]["low"],
        singles["accuracy"]["high"],
    )


def test_the_wilson_interval_matches_the_figures_of_the_docs():
    # docs/RESEARCH.md: 10 of 10 right is 72 to 100%; docs/UX.md: 18 of 19 right is 74 to 99%
    low, high = wilson_interval(np.array([1.0, 18 / 19, 0.0]), np.array([10, 19, 10]))
    assert low.round(4).tolist() == [0.7225, 0.7536, 0.0]
    assert high.round(4).tolist() == [1.0, 0.9906, 0.2775]


def test_a_perfect_score_has_the_wilson_interval_of_its_groups_not_a_range_of_no_width():
    # 10 images of "a" in 10 groups and 20 of "b" in 18 groups (two pairs of near-copies), all right
    truth = ["a"] * 10 + ["b"] * 20
    groups = [f"a{number}" for number in range(10)] + [
        f"b{number // 2 if number < 4 else number}" for number in range(20)
    ]
    result = measure(truth, truth, ["likely"] * 30, groups)
    assert result["groups"] == 28
    perfect = {"value": 1.0, "low": 0.8794, "high": 1.0, "bound": "wilson"}
    assert result["accuracy"] == result["macro_f1"] == result["balanced_accuracy"] == perfect
    recall = {item["class"]: item["recall"] for item in result["classes"]}
    assert recall["a"] == {"value": 1.0, "low": 0.7225, "high": 1.0, "bound": "wilson"}
    assert recall["b"] == {"value": 1.0, "low": 0.8241, "high": 1.0, "bound": "wilson"}


def test_only_the_numbers_whose_draws_never_vary_take_the_wilson_interval():
    # "a" all right, "b" all called "a": accuracy varies from draw to draw, each recall does not
    truth = ["a"] * 10 + ["b"] * 10
    result = measure(truth, ["a"] * 20, ["uncertain"] * 20, [str(number) for number in range(20)])
    assert result["accuracy"]["value"] == 0.5 and "bound" not in result["accuracy"]
    assert result["accuracy"]["low"] < 0.5 < result["accuracy"]["high"]
    recall = {item["class"]: item["recall"] for item in result["classes"]}
    assert recall["a"] == {"value": 1.0, "low": 0.7225, "high": 1.0, "bound": "wilson"}
    assert recall["b"] == {"value": 0.0, "low": 0.0, "high": 0.2775, "bound": "wilson"}


def test_each_class_has_its_precision_and_f1_with_an_interval():
    # "b" takes 2 images of "a" and gives 1 to "a": precision a 18/19, b 14/16; F1 a 36/39, b 28/31
    rows = {row["class"]: row for row in measure(TRUTH, ANSWERED, LEVELS, SINGLES)["classes"]}
    assert rows["a"]["precision"]["value"] == pytest.approx(18 / 19, abs=1e-4)
    assert rows["b"]["precision"]["value"] == pytest.approx(14 / 16, abs=1e-4)
    assert rows["a"]["f1"]["value"] == pytest.approx(36 / 39, abs=1e-4)
    assert rows["b"]["f1"]["value"] == pytest.approx(28 / 31, abs=1e-4)
    for row in rows.values():
        assert row["precision"]["low"] <= row["precision"]["value"] <= row["precision"]["high"]
        assert row["f1"]["low"] <= row["f1"]["value"] <= row["f1"]["high"]


def test_a_class_that_takes_the_images_of_another_has_full_recall_and_a_low_precision():
    truth = ["a"] * 10 + ["b"] * 10
    answered = ["a"] * 10 + ["a"] * 5 + ["b"] * 5
    rows = measure(truth, answered, ["likely"] * 20, [str(n) for n in range(20)])["classes"]
    assert (rows[0]["recall"]["value"], rows[0]["precision"]["value"]) == (
        1.0,
        pytest.approx(10 / 15, abs=1e-4),
    )
    assert rows[1]["precision"] == {
        "value": 1.0,
        "low": pytest.approx(0.5655, abs=1e-3),
        "high": 1.0,
        "bound": "wilson",
    }


def test_the_confusion_matrix_has_the_truth_in_the_rows_and_the_answer_in_the_columns():
    result = measure(TRUTH, ANSWERED, LEVELS, SINGLES)
    assert result["confusion"] == {"classes": ["a", "b"], "counts": [[18, 2], [1, 14]]}
    assert "confusion" not in measure(["a"] * 3, ["a"] * 3, ["likely"] * 3, ["1", "2", "3"])


def test_likely_coverage_and_dont_know_are_counted():
    result = measure(TRUTH, ANSWERED, LEVELS, SINGLES)
    # the first 30 answers are Likely: 18 + 10 right of them (a: 18 right, then 2 wrong; b: 8 right so far)
    likely_right = sum(1 for truth, answer in zip(TRUTH[:30], ANSWERED[:30], strict=True) if truth == answer)
    likely = result["likely"]
    assert (likely["n"], likely["share"], likely["enough"]) == (30, round(30 / 35, 4), True)
    assert likely["right"] == likely_right
    assert likely["accuracy"]["value"] == round(likely_right / 30, 4)
    assert likely["accuracy"]["low"] < likely["accuracy"]["value"] <= likely["accuracy"]["high"]
    assert (likely["min_answers"], likely["target"]) == (10, 0.9)
    assert result["dont_know"] == {"n": 1}
    none = measure(TRUTH, ANSWERED, ["uncertain"] * 35, SINGLES)["likely"]
    assert (none["n"], none["share"], none["right"], none["accuracy"]) == (0, 0.0, 0, None)


def test_a_few_likely_answers_give_only_the_counts():
    found = measure(TRUTH, ANSWERED, ["likely"] * 3 + ["uncertain"] * 32, SINGLES)["likely"]
    assert (found["n"], found["right"], found["enough"], found["accuracy"]) == (3, 3, False, None)


def test_likely_answers_all_right_get_the_wilson_interval_of_their_groups():
    truth = ["a"] * 12 + ["b"] * 12
    found = measure(truth, truth, ["likely"] * 12 + ["uncertain"] * 12, [str(n) for n in range(24)])["likely"]
    assert found["accuracy"]["value"] == 1.0 and found["accuracy"]["bound"] == "wilson"
    assert found["accuracy"]["low"] < 0.9 < found["accuracy"]["high"]


def test_a_class_below_the_floor_says_not_enough_data_and_keeps_the_counts():
    truth = ["a"] * 12 + ["b"] * (FLOOR_PER_CLASS - 1)
    result = measure(truth, truth, ["likely"] * len(truth), [str(n) for n in range(len(truth))])
    assert result["status"] == NOT_ENOUGH_DATA and result["n"] == 21
    assert [(item["class"], item["n"], item["enough"]) for item in result["classes"]] == [
        ("a", 12, True),
        ("b", 9, False),
    ]
    assert "accuracy" not in result and "macro_f1" not in result


def test_a_class_of_the_model_with_no_reference_image_is_listed_and_withholds_the_headline():
    result = measure(TRUTH, ANSWERED, LEVELS, SINGLES, classes=["a", "b", "c"])
    assert result["status"] == NOT_ENOUGH_DATA and "macro_f1" not in result
    assert [(item["class"], item["n"], item["enough"]) for item in result["classes"]][-1] == ("c", 0, False)
    assert measure(TRUTH, ANSWERED, LEVELS, SINGLES, classes=["a", "b"])["status"] == MEASURED


def test_without_reference_images_there_is_nothing_to_measure():
    result = measure([], [], [], [])
    assert result["status"] == NO_REFERENCE and result["n"] == 0 and result["classes"] == []


def test_an_answer_with_a_class_the_reference_does_not_have_still_counts():
    truth = ["a"] * 10 + ["b"] * 10
    answered = ["a"] * 10 + ["c"] * 10
    result = measure(truth, answered, ["likely"] * 20, [str(n) for n in range(20)])
    assert result["accuracy"]["value"] == 0.5
    assert result["macro_f1"]["value"] == pytest.approx((1.0 + 0.0 + 0.0) / 3, abs=1e-4)  # a, b, c
    assert result["balanced_accuracy"]["value"] == 0.5  # only the classes of the truth


def test_confusion_metrics_ignore_classes_that_never_appear():
    confusion = np.array([[5, 0, 0], [1, 4, 0], [0, 0, 0]])
    accuracy, macro, balanced, recall = confusion_metrics(confusion)
    assert accuracy == pytest.approx(0.9) and balanced == pytest.approx((1.0 + 0.8) / 2)
    assert np.isnan(recall[2]) and macro == pytest.approx((10 / 11 + 8 / 9) / 2)


def test_the_import_keeps_its_margin_above_the_floor_of_the_measure():
    assert MEASURE_FLOOR == FLOOR_PER_CLASS == FLOOR_PER_SIDE
