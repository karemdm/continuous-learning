import pytest
from tests.continuous_learning.ml.measure.conftest import entries_of

from continuous_learning.core.errors_ml import CoverageNotAvailable
from continuous_learning.ml.anomaly.compare_anomaly import write_reference_scores
from continuous_learning.ml.measure import coverage_read as reader
from continuous_learning.ml.versions.models import reserve_number, write_card
from continuous_learning.ml.versions.versions import write_answers


def classifier(tmp_path, count=40, threshold=0.5, card=None):
    """Two classes; the margin is the position of the image, right when it is at least 0.2."""
    number = reserve_number(tmp_path)
    write_card(
        tmp_path, number, {"type": "classification", "head": {"margin_threshold": threshold}, **(card or {})}
    )
    names = ["a", "b"] * (count // 2)
    answers = {}
    for n, name in enumerate(names):
        margin = n / count
        answers[f"i{n:03d}"] = {
            "class": name if margin >= 0.2 else "z",
            "margin": margin,
            "level": "dont_know" if n == 0 else "likely",
        }
    write_answers(tmp_path, number, answers)
    return number, entries_of(names)


def test_a_classifier_is_drawn_from_its_kept_answers(tmp_path):
    number, entries = classifier(tmp_path)
    found = reader.version_coverage(tmp_path, "classification", number, entries, {}, target=0.85)
    assert found["status"] == "measured" and found["n"] == 40 and found["floor"] == 10
    assert found["model"] == number and found["type"] == "classification"
    assert found["current"]["level"] == 0.5 and found["current"]["n"] == 20
    assert found["current"]["accuracy"]["value"] == 1.0
    assert found["target"]["reachable"] and found["target"]["level"]["level"] >= 0.1


def test_a_target_reached_only_on_the_images_that_chose_it_is_out_of_reach_apart(tmp_path):
    number, entries = classifier(tmp_path)
    found = reader.version_coverage(
        tmp_path,
        "classification",
        number,
        entries,
        {},
        target=0.85,
        apart=lambda *_: {"accuracy": None, "n": 3},
    )
    asked = found["target"]
    assert not asked["reachable"] and asked["reason"] == "unreachable_apart" and asked["apart"]["n"] == 3
    kept = reader.version_coverage(
        tmp_path,
        "classification",
        number,
        entries,
        {},
        target=0.85,
        apart=lambda *_: {"accuracy": {}, "n": 20},
    )
    assert kept["target"]["reachable"] and kept["target"]["apart"]["n"] == 20


def test_a_class_below_the_floor_gives_not_enough_data(tmp_path):
    number, entries = classifier(tmp_path, count=16)
    found = reader.version_coverage(tmp_path, "classification", number, entries, {})
    assert found["status"] == "not_enough_data" and "curve" not in found


def test_a_version_without_answers_or_a_type_without_levels_is_refused(tmp_path):
    number = reserve_number(tmp_path)
    write_card(tmp_path, number, {"type": "classification"})
    with pytest.raises(CoverageNotAvailable) as refused:
        reader.version_coverage(tmp_path, "classification", number, entries_of(["a"] * 20), {})
    assert (
        refused.value.code == "coverage_not_available"
        and refused.value.params["reason"] == "answers_not_kept"
    )
    boxes = reserve_number(tmp_path)
    write_card(tmp_path, boxes, {"type": "detection"})
    with pytest.raises(CoverageNotAvailable) as other:
        reader.version_coverage(tmp_path, "detection", boxes, {}, {})
    assert other.value.params["reason"] == "type"


def anomaly(tmp_path, normals=20, defects=20, likely_abnormal=0.7):
    number = reserve_number(tmp_path)
    card = {"type": "anomaly", "levels": {"threshold": 0.4, "likely_abnormal": likely_abnormal}}
    write_card(tmp_path, number, card)
    names = ["n"] * normals + ["d"] * defects
    scores = {}
    for index, name in enumerate(names):
        scores[f"i{index:03d}"] = (0.1 + 0.01 * index) if name == "n" else 0.5 + 0.02 * (index - normals)
    scores["i000"] = 0.6  # a normal image the model got wrong
    write_reference_scores(tmp_path, number, scores)
    return number, entries_of(names)


def test_an_anomaly_version_is_drawn_from_its_image_scores(tmp_path):
    number, entries = anomaly(tmp_path)
    found = reader.version_coverage(tmp_path, "anomaly", number, entries, {}, {}, "n", target=0.7)
    assert found["status"] == "measured" and found["floor"] == 10 and found["type"] == "anomaly"
    levels = [row["level"] for row in found["curve"]]
    assert levels == sorted(levels, reverse=True) and min(levels) > 0.4  # only above the threshold
    assert found["current"]["level"] == 0.7 and found["current"]["accuracy"]["value"] == 1.0
    assert found["target"]["reachable"]


def test_an_anomaly_side_below_the_floor_gives_not_enough_data(tmp_path):
    number, entries = anomaly(tmp_path, normals=20, defects=6)
    found = reader.version_coverage(tmp_path, "anomaly", number, entries, {}, {}, "n")
    assert found["status"] == "not_enough_data" and "curve" not in found


def test_an_anomaly_version_with_no_level_has_no_current_level(tmp_path):
    number, entries = anomaly(tmp_path, likely_abnormal=None)
    found = reader.version_coverage(tmp_path, "anomaly", number, entries, {}, {}, "n")
    assert found["current"]["level"] is None and found["current"]["n"] == 0


def test_the_points_and_the_floors_are_read_from_answers_in_memory():
    reference = {"i0": "a", "i1": "b", "i2": "a"}
    answers = {
        "i0": {"class": "a", "margin": 0.4, "level": "likely"},
        "i1": {"class": "a", "level": "dont_know"},
    }
    scores, right, groups, truth = reader.classification_points(answers, reference, {"i0": "g"})
    assert (
        scores == [0.4, float("-inf")]
        and right == [True, False]
        and groups == ["g", "i1"]
        and truth == ["a", "b"]
    )
    kept = {"i0": 0.9, "i1": 0.2, "i2": 0.7}
    points = reader.anomaly_points(kept, reference, {}, "a", 0.5)
    assert points[0] == [0.9, float("-inf"), 0.7] and points[1] == [False, True, False]
    assert reader.classes_enough(["a"] * 10 + ["b"] * 10) and not reader.classes_enough(
        ["a"] * 10 + ["b"] * 9
    )
    # a class of the model with no image kept to measure stops the curve, as it stops the measure
    assert not reader.classes_enough(["a"] * 10 + ["b"] * 10, ["a", "b", "c"])
    assert reader.sides_enough([True] * 10 + [False] * 10) and not reader.sides_enough([True] * 20)
