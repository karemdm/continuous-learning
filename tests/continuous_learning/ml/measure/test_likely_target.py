import numpy as np
from tests.continuous_learning.ml.measure.conftest import entries_of

from continuous_learning.ml.anomaly.anomaly import Levels, Threshold
from continuous_learning.ml.embeddings.head_fit import fit
from continuous_learning.ml.embeddings.heads import Predictions
from continuous_learning.ml.measure import likely_target as lt
from continuous_learning.ml.measure.likely_choice import write_choice
from continuous_learning.ml.versions.models import reserve_number, write_card

ACCURACY = {"value": 0.97, "low": 0.9123, "high": 0.99}


def chosen(tmp_path, kind="classification", target=0.9, at="2026-12-01T00:00:00Z"):
    number = reserve_number(tmp_path)
    write_card(tmp_path, number, {"type": kind})
    choice = {"level": 0.3, "target": target, "n": 20, "accuracy": ACCURACY, "measured": 40, "chosen_at": at}
    write_choice(tmp_path, number, choice)
    return number


def answers(count=40):
    """Two classes; the margin is the position of the image, right when it is at least 0.2."""
    names = ["a", "b"] * (count // 2)
    margins = np.array([n / count for n in range(count)])
    top = [0 if (name == "a") == (margins[n] >= 0.2) else 1 for n, name in enumerate(names)]
    levels = ["dont_know"] + ["uncertain"] * (count - 1)
    empty = np.zeros((count, 2))
    predictions = Predictions(
        ("a", "b"), empty, np.array(top), margins, np.zeros(count), levels, empty, empty
    )
    return names, predictions


def head():
    x = np.eye(4, dtype=np.float32)
    return fit(x, ["a", "a", "b", "b"])


def test_the_target_chosen_last_on_the_type_is_the_one_used(tmp_path):
    assert lt.saved_target(tmp_path, "classification") is None
    first = chosen(tmp_path, target=0.9, at="2026-12-02T00:00:00Z")
    chosen(tmp_path, target=0.8, at="2026-12-01T00:00:00Z")
    chosen(tmp_path, kind="anomaly", target=0.7, at="2026-12-03T00:00:00Z")
    assert lt.saved_target(tmp_path, "classification") == {"target": 0.9, "model": first}
    assert lt.saved_target(tmp_path, "anomaly")["target"] == 0.7


def test_a_choice_without_a_target_keeps_the_low_end_of_its_interval(tmp_path):
    number = chosen(tmp_path, target=None)
    assert lt.saved_target(tmp_path, "classification") == {"target": 0.912, "model": number}


def test_the_exact_cut_is_the_lowest_score_at_a_rounded_level():
    assert lt.exact_cut([0.1, 0.1234567, 0.5, float("-inf")], 0.123457) == 0.1234567


def test_without_a_target_a_version_keeps_its_own_level():
    used = lt.level_for(([], [], [], []), False, 0.4, None)
    assert used == {
        "source": "own",
        "target": None,
        "from_model": None,
        "reason": None,
        "level": 0.4,
        "own": 0.4,
    }


def test_below_the_floor_or_out_of_reach_the_own_level_is_kept_and_said():
    scores = [n / 40 for n in range(40)]
    right = [score >= 0.2 for score in scores]
    points = (scores, right, [f"g{n}" for n in range(40)], ["a"] * 40)
    short = lt.level_for(points, False, 0.4, {"target": 0.9, "model": 2})
    assert short["source"] == "own" and short["reason"] == "not_enough_data" and short["level"] == 0.4
    far = lt.level_for(points, True, 0.4, {"target": 0.999, "model": 2})
    assert far["source"] == "own" and far["reason"] == "unreachable" and far["from_model"] == 2
    reached = lt.level_for(points, True, 0.4, {"target": 0.85, "model": 2})
    assert reached["source"] == "target" and reached["reason"] is None and reached["target"] == 0.85
    assert reached["level"] < 0.4 and reached["accuracy"]["low"] >= 0.85 and reached["measured"] == 40


def test_relevel_sorts_on_the_margin_a_suggestion_keeps():
    levels = lt.relevel(
        ["dont_know", "uncertain", "likely", "uncertain"], np.array([0.9, 0.29996, 0.1, 0.5]), 0.3
    )
    assert levels == ["dont_know", "likely", "uncertain", "likely"]


def test_a_classifier_takes_the_level_that_reaches_the_target(tmp_path):
    chosen(tmp_path, target=0.85)
    names, predictions = answers()
    ids = sorted(entries_of(names))
    model = head()
    new_model, new_predictions, used = lt.classification_level(
        tmp_path, "classification", (model, predictions, ids), entries_of(names), {}, []
    )
    assert used["source"] == "target" and new_model.margin_threshold == used["level"]
    likely = sum(level == "likely" for level in new_predictions.level)
    assert likely == used["n"] and new_predictions.level[0] == "dont_know"
    assert all(
        predictions.margin[n] >= used["level"]
        for n, level in enumerate(new_predictions.level)
        if level == "likely"
    )


def test_a_classifier_out_of_reach_keeps_its_answers(tmp_path):
    chosen(tmp_path, target=0.999)
    names, predictions = answers()
    model = head()
    found = (model, predictions, sorted(entries_of(names)))
    same_model, same, used = lt.classification_level(
        tmp_path, "classification", found, entries_of(names), {}, []
    )
    assert used["reason"] == "unreachable" and same is predictions and same_model is model


def levels_of(likely_abnormal=float("inf")):
    return Levels(Threshold(0.4, 0.2, 20), likely_abnormal, float("-inf"), {}, {}, None, None)


def test_an_anomaly_version_takes_the_likely_abnormal_level_of_the_target(tmp_path):
    names = ["n"] * 20 + ["d"] * 20
    reference = dict(zip(sorted(entries_of(names)), names, strict=True))
    scores = {
        image_id: (0.1 if name == "n" else 0.5 + 0.01 * n)
        for n, (image_id, name) in enumerate(reference.items())
    }
    levels, used = lt.anomaly_level(tmp_path, "anomaly", levels_of(), (scores, reference), {}, "n")
    assert used["source"] == "own" and used["target"] is None and used["own"] is None
    chosen(tmp_path, kind="anomaly", target=0.8)
    levels, used = lt.anomaly_level(tmp_path, "anomaly", levels_of(), (scores, reference), {}, "n")
    assert used["source"] == "target" and levels.likely_abnormal == used["level"] and used["n"] == 20


def finetune_answers(count=40):
    names, predictions = answers(count)
    found = {
        f"i{n:03d}": {
            "class": predictions.classes[int(predictions.top[n])],
            "margin": round(float(predictions.margin[n]), 4),
            "level": "uncertain",
        }
        for n in range(count)
    }
    return names, found


def test_a_fine_tuned_version_takes_the_level_that_reaches_the_target(tmp_path):
    chosen(tmp_path, target=0.85)
    names, found = finetune_answers()
    cut, used = lt.finetune_level(tmp_path, "classification", found, 0.9, entries_of(names), {}, [])
    assert used["source"] == "target" and cut == used["level"] and cut < 0.9
    likely = {image_id for image_id, answer in found.items() if answer["level"] == "likely"}
    assert len(likely) == used["n"]
    assert all(found[image_id]["margin"] >= cut for image_id in likely)


def test_a_fine_tuned_version_out_of_reach_keeps_its_threshold_and_says_so(tmp_path):
    chosen(tmp_path, target=0.999)
    names, found = finetune_answers()
    cut, used = lt.finetune_level(tmp_path, "classification", found, 0.5, entries_of(names), {}, [])
    assert cut == 0.5 and used["reason"] == "unreachable" and used["source"] == "own"
    assert {answer["level"] for answer in found.values()} == {"uncertain"}


def test_a_fine_tuned_version_without_a_target_keeps_its_own_level(tmp_path):
    names, found = finetune_answers()
    cut, used = lt.finetune_level(tmp_path, "classification", found, float("inf"), entries_of(names), {}, [])
    assert (
        cut == float("inf") and used["source"] == "own" and used["level"] is None and used["target"] is None
    )


def test_a_level_from_a_target_is_counted_with_cross_fitting(tmp_path):
    chosen(tmp_path, target=0.85)
    names, found = finetune_answers()
    _, used = lt.finetune_level(tmp_path, "classification", found, 0.9, entries_of(names), {}, [])
    apart = used["cross_fitted"]
    assert apart["counted"] == "cross_fitted" and apart["folds"] == 5
    assert apart["n"] >= apart["right"] and 0 <= apart["coverage"] <= 1


def test_cross_fitting_below_the_floor_has_no_accuracy():
    points = (
        [0.9, 0.8, 0.1, 0.2] * 2,
        [True, True, False, False] * 2,
        [f"g{n}" for n in range(8)],
        ["a"] * 8,
    )
    apart = lt.crossfit_likely(points, None, 0.9)
    assert apart["accuracy"] is None and apart["n"] <= 8


def test_a_target_reached_only_on_the_images_that_chose_it_is_not_used():
    count = 36
    points = (
        [0.5 + n / 100 for n in range(count)],
        [True] * count,
        [f"g{n}" for n in range(count)],
        ["a", "b", "c"] * (count // 3),
    )
    used = lt.level_for(points, True, None, {"target": 0.9, "model": 2})
    assert used["source"] == "own" and used["reason"] == "unreachable_apart" and used["level"] is None
    assert used["measured"] == count and used["cross_fitted"]["accuracy"] is None
    assert used["cross_fitted"]["n"] < 10
