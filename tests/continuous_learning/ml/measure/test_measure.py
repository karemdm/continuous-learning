import numpy as np
import pytest

from continuous_learning.ml.measure.measure import (
    FLOOR_PER_CLASS,
    MEASURED,
    NO_REFERENCE,
    NOT_ENOUGH_DATA,
    confusion_metrics,
    measure,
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
    accuracy = one_group["accuracy"]
    assert accuracy["low"] == accuracy["value"] == accuracy["high"] == pytest.approx(32 / 35, abs=1e-4)
    blocks = measure(TRUTH, ANSWERED, LEVELS, [str(number // 12) for number in range(35)])
    singles = measure(TRUTH, ANSWERED, LEVELS, SINGLES)
    assert blocks["groups"] == 3 and singles["groups"] == 35
    assert blocks["accuracy"]["value"] == singles["accuracy"]["value"]
    assert (blocks["accuracy"]["low"], blocks["accuracy"]["high"]) != (
        singles["accuracy"]["low"],
        singles["accuracy"]["high"],
    )


def test_the_confusion_matrix_has_the_truth_in_the_rows_and_the_answer_in_the_columns():
    result = measure(TRUTH, ANSWERED, LEVELS, SINGLES)
    assert result["confusion"] == {"classes": ["a", "b"], "counts": [[18, 2], [1, 14]]}
    assert "confusion" not in measure(["a"] * 3, ["a"] * 3, ["likely"] * 3, ["1", "2", "3"])


def test_likely_coverage_and_dont_know_are_counted():
    result = measure(TRUTH, ANSWERED, LEVELS, SINGLES)
    # the first 30 answers are Likely: 18 + 10 right of them (a: 18 right, then 2 wrong; b: 8 right so far)
    likely_right = sum(1 for truth, answer in zip(TRUTH[:30], ANSWERED[:30], strict=True) if truth == answer)
    assert result["likely"] == {
        "n": 30,
        "share": round(30 / 35, 4),
        "accuracy": round(likely_right / 30, 4),
    }
    assert result["dont_know"] == {"n": 1}
    none = measure(TRUTH, ANSWERED, ["uncertain"] * 35, SINGLES)
    assert none["likely"] == {"n": 0, "share": 0.0, "accuracy": None}


def test_a_class_below_the_floor_says_not_enough_data_and_keeps_the_counts():
    truth = ["a"] * 12 + ["b"] * (FLOOR_PER_CLASS - 1)
    result = measure(truth, truth, ["likely"] * len(truth), [str(n) for n in range(len(truth))])
    assert result["status"] == NOT_ENOUGH_DATA and result["n"] == 21
    assert [(item["class"], item["n"], item["enough"]) for item in result["classes"]] == [
        ("a", 12, True),
        ("b", 9, False),
    ]
    assert "accuracy" not in result and "macro_f1" not in result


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
