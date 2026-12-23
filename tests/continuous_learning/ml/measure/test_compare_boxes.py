import random

import pytest

from continuous_learning.core.errors_ml import ModelsNotComparable
from continuous_learning.ml.detection.box_matching import ImageBoxes, Reference
from continuous_learning.ml.measure import compare as cmp
from continuous_learning.ml.measure import compare_boxes as cb

RIGHT = [0.0, 0.0, 10.0, 10.0]
WRONG = [50.0, 50.0, 60.0, 60.0]


class Stop:
    def __init__(self, after):
        self.after = after
        self.seen = []

    def progress(self, done, total, unit="items"):
        self.seen.append((done, total))

    def cancelled(self):
        return len(self.seen) >= self.after


def references(count, label="cat", grouped=False):
    return [
        ImageBoxes(f"i{n:03d}", [Reference(label, RIGHT)], [], f"g{n // 2}" if grouped else None)
        for n in range(count)
    ]


def side(number, answers, classes=("cat",)):
    return cb.BoxSide({"number": number, "classes": list(classes), "family": "f", "variant": "v"}, answers)


def boxes(*items):
    return {"boxes": [{"class": label, "bbox": bbox, "score": score} for label, bbox, score in items]}


def half_and_all(count=40):
    first = {
        f"i{n:03d}": boxes(("cat", RIGHT, 0.9)) if n % 2 == 0 else boxes(("cat", WRONG, 0.3))
        for n in range(count)
    }
    second = {f"i{n:03d}": boxes(("cat", RIGHT, 0.9)) for n in range(count)}
    return side(1, first), side(2, second)


def test_the_golden_pair_gives_the_known_difference_and_better():
    first, second = half_and_all()
    result = cb.compare_boxes(first, second, references(40), groups_computed=False)
    assert result is not None
    assert result["a"]["map50"] == pytest.approx(51 / 101, abs=1e-4) and result["b"]["map50"] == 1.0
    assert result["difference"]["value"] == pytest.approx(1 - 51 / 101, abs=1e-4)
    assert result["difference"]["low"] > 0 and result["verdict"] == cmp.BETTER
    assert result["discordant"] == {"b_only": 20, "a_only": 0, "floor": cmp.DISCORDANT_FLOOR}
    assert result["recall"]["difference"]["value"] == 0.5 and not result["blocked"]
    assert result["n"] == {"images": 40, "instances": 40} and result["groups"] == 40
    assert result["subset"] == {"total": 40, "used": 40, "cap": 300}
    assert result["primary"] == "map50" and result["classes"][0]["verdict"] == cmp.BETTER
    assert not result["approximate"] and result["small_sample"] and not result["groups_computed"]


def test_the_same_pair_gives_the_same_numbers():
    first, second = half_and_all()
    assert cb.compare_boxes(first, second, references(40), False) == cb.compare_boxes(
        first, second, references(40), False
    )


def test_swapping_a_and_b_negates_the_difference_and_mirrors_the_verdict():
    first, second = half_and_all()
    forward = cb.compare_boxes(first, second, references(40), False)
    backward = cb.compare_boxes(second, first, references(40), False)
    assert forward is not None and backward is not None
    assert backward["difference"] == {
        "value": -forward["difference"]["value"],
        "low": -forward["difference"]["high"],
        "high": -forward["difference"]["low"],
    }
    assert backward["verdict"] == cb.WORSE and backward["worse_on"] == ["cat"]


def test_the_order_of_the_images_does_not_matter():
    first, second = half_and_all()
    shuffled = references(40, grouped=True)
    random.Random(3).shuffle(shuffled)
    assert cb.compare_boxes(first, second, shuffled, True) == cb.compare_boxes(
        first, second, references(40, grouped=True), True
    )


def test_a_better_ranking_without_more_boxes_found_is_held_back():
    first = {f"i{n:03d}": boxes(("cat", RIGHT, 0.5), ("cat", WRONG, 0.9)) for n in range(40)}
    second = {f"i{n:03d}": boxes(("cat", RIGHT, 0.9), ("cat", WRONG, 0.5)) for n in range(40)}
    result = cb.compare_boxes(side(1, first), side(2, second), references(40), False)
    assert result is not None and result["difference"]["low"] > 0
    assert result["verdict"] == cmp.NO_CLEAR_DIFFERENCE and result["blocked"]
    assert result["discordant"]["b_only"] == 0


def test_a_class_one_version_never_had_is_listed_apart_and_not_counted():
    first, second = half_and_all()
    newer = cb.BoxSide({**second.card, "classes": ["cat", "dog"]}, second.answers)
    images = [
        ImageBoxes(image.image_id, [*image.references, Reference("dog", WRONG)], [], None)
        for image in references(40)
    ]
    result = cb.compare_boxes(first, newer, images, False)
    assert result is not None and result["only_in"] == {"a": [], "b": ["dog"]}
    assert [row["class"] for row in result["classes"]] == ["cat"] and result["n"]["instances"] == 40


def test_few_boxes_give_not_enough_data_without_a_headline():
    first, second = half_and_all(6)
    result = cb.compare_boxes(first, second, references(6), False)
    assert result is not None and result["verdict"] == cb.NOT_ENOUGH_DATA and "difference" not in result
    assert result["a"]["map50"] is None and result["approximate"]
    assert result["classes"][0] == {"class": "cat", "images": 6, "instances": 6, "enough": False}


def test_only_the_images_both_answered_are_compared():
    first, second = half_and_all()
    del first.answers["i000"]  # type: ignore[attr-defined]
    result = cb.compare_boxes(first, second, references(40), False)
    assert result is not None and result["n"]["images"] == 39


def test_no_shared_class_or_no_common_reference_is_not_comparable():
    first, second = half_and_all()
    with pytest.raises(ModelsNotComparable) as no_class:
        cb.compare_boxes(first, side(2, second.answers, ("dog",)), references(40), False)
    assert no_class.value.params["reason"] == "no_common_classes"
    with pytest.raises(ModelsNotComparable) as no_reference:
        cb.compare_boxes(first, second, references(40, label="dog"), False)
    assert no_reference.value.params["reason"] == "no_common_reference"


def test_a_cancel_stops_between_classes_and_progress_counts_them():
    first, second = half_and_all()
    stop = Stop(after=0)
    assert cb.compare_boxes(first, second, references(40), False, stop) is None
    going = Stop(after=99)
    assert cb.compare_boxes(first, second, references(40), False, going) is not None
    assert going.seen == [(0, 1), (1, 1)]


def test_the_saved_threshold_comes_from_the_measure_then_the_parameters():
    assert (
        cb.saved_threshold({"measure": {"score_threshold": 0.4}, "params": {"score_threshold": 0.3}}) == 0.4
    )
    assert cb.saved_threshold({"params": {"score_threshold": 0.3}}) == 0.3
    assert cb.saved_threshold({}) == cb.DEFAULT_SCORE_THRESHOLD


def test_a_threshold_left_at_auto_reads_the_tuned_one_or_the_default():
    tuned = {"params": {"score_threshold": "auto"}, "tuned": {"score_threshold": 0.4}}
    assert cb.saved_threshold(tuned) == 0.4
    assert cb.saved_threshold({"params": {"score_threshold": "auto"}}) == cb.DEFAULT_SCORE_THRESHOLD
