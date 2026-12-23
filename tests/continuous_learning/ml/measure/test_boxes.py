"""Tests of the detection measure: hand-worked numbers, intervals, the floor, the subset, the error data."""

from dataclasses import replace

import numpy as np
import pytest

from continuous_learning.ml.detection.box_matching import Detection, ImageBoxes, Reference, match_dataset
from continuous_learning.ml.measure.boxes import (
    CHECK_SET,
    SMALL_CLASS,
    SUBSET_CAP,
    choose_subset,
    evaluation_subset,
    image_matches,
    measure_boxes,
    precision_recall_curve,
    quotas,
)
from continuous_learning.ml.measure.measure import MEASURED, NO_REFERENCE, NOT_ENOUGH_DATA

BOX = [0.0, 0.0, 20.0, 10.0]


def two_classes(found_a: int = 5, refs_a: int = 10, groups: bool = False) -> list[ImageBoxes]:
    """Class ``a``: ``refs_a`` boxes, the first ``found_a`` found. Class ``b``: 10 boxes, all found."""
    images = []
    for number in range(refs_a):
        predictions = [Detection("a", BOX, 0.9)] if number < found_a else []
        images.append(
            ImageBoxes(
                f"a{number}", [Reference("a", BOX)], predictions, f"g{number // 5}" if groups else None
            )
        )
    for number in range(10):
        images.append(ImageBoxes(f"b{number}", [Reference("b", BOX)], [Detection("b", BOX, 0.8)]))
    return images


def test_the_numbers_are_worked_out_by_hand():
    """Class a: 10 boxes, 5 found (AP 51 / 101); class b: 10 boxes, all found (AP 1).

    mAP50 = (51 / 101 + 1) / 2. At the default score threshold all predictions count: recall 15 / 20,
    precision 1; class a recall 0.5.
    """
    measured = measure_boxes(two_classes())
    summary = measured.summary
    assert summary["status"] == MEASURED and summary["source"] == "reference"
    assert summary["n"] == {"images": 20, "instances": 20}
    assert summary["map50"]["value"] == pytest.approx((51 / 101 + 1) / 2, abs=1e-4)
    assert summary["map50_95"]["value"] == pytest.approx((51 / 101 + 1) / 2, abs=1e-4)
    assert summary["recall"]["value"] == 0.75 and summary["precision"]["value"] == 1.0
    assert summary["score_threshold"] == 0.25 and summary["iou"] == 0.5
    classes = {item["class"]: item for item in summary["classes"]}
    assert classes["a"]["ap50"]["value"] == pytest.approx(51 / 101, abs=1e-4)
    assert classes["a"]["recall"]["value"] == 0.5 and classes["b"]["recall"]["value"] == 1.0
    assert (classes["a"]["images"], classes["a"]["instances"], classes["a"]["enough"]) == (10, 10, True)
    assert summary["subset"] == {"total": 20, "used": 20, "cap": SUBSET_CAP}


def test_the_score_threshold_changes_recall_and_precision_not_ap():
    """With the threshold at 0.85 only class a predictions (0.9) count: 5 hits of 20 boxes."""
    summary = measure_boxes(two_classes(), score_threshold=0.85).summary
    assert summary["recall"]["value"] == 0.25 and summary["precision"]["value"] == 1.0
    assert summary["map50"]["value"] == pytest.approx((51 / 101 + 1) / 2, abs=1e-4)
    b = next(item for item in summary["classes"] if item["class"] == "b")
    assert b["recall"]["value"] == 0.0 and b["precision"]["value"] is None  # nothing predicted: no precision


def test_the_source_is_recorded():
    assert measure_boxes(two_classes(), source=CHECK_SET).summary["source"] == "check_set"
    with pytest.raises(ValueError, match="source"):
        measure_boxes(two_classes(), source="elsewhere")


def test_the_interval_brackets_the_value_and_the_seed_makes_it_repeat():
    first = measure_boxes(two_classes()).summary
    again = measure_boxes(two_classes()).summary
    other = measure_boxes(two_classes(), seed=5).summary
    assert first == again and first["seed"] == 0 and first["resamples"] == 1000
    for key in ("map50", "map50_95", "recall"):
        assert first[key]["low"] <= first[key]["value"] <= first[key]["high"]
    assert first["map50"]["low"] < first["map50"]["high"]
    assert other["map50"] != first["map50"]


def test_near_duplicate_groups_widen_the_interval():
    """Images of one group answer alike, so grouping them leaves less independent evidence."""
    alone = measure_boxes(two_classes(found_a=5, refs_a=10), resamples=300).summary["map50"]
    together = measure_boxes(two_classes(found_a=5, refs_a=10, groups=True), resamples=300).summary
    assert together["groups"] == 2 + 10
    assert together["map50"]["high"] - together["map50"]["low"] > alone["high"] - alone["low"]


def test_a_perfect_detector_has_the_wilson_interval_of_its_groups():
    """Every box found, none extra: every draw gives 1, so each number takes the Wilson interval of 1.

    Class a is in 2 groups of 5 images, class b in 10 images of their own: 12 groups in all.
    """
    summary = measure_boxes(two_classes(found_a=10, groups=True)).summary
    assert summary["groups"] == 12
    for key in ("map50", "map50_95", "recall", "precision"):
        assert summary[key] == {"value": 1.0, "low": 0.7575, "high": 1.0, "bound": "wilson"}
    classes = {item["class"]: item for item in summary["classes"]}
    assert classes["a"]["ap50"] == {"value": 1.0, "low": 0.3424, "high": 1.0, "bound": "wilson"}
    assert classes["b"]["recall"] == {"value": 1.0, "low": 0.7225, "high": 1.0, "bound": "wilson"}


def test_a_class_below_the_floor_is_not_enough_data():
    measured = measure_boxes(two_classes(refs_a=9, found_a=9))
    summary = measured.summary
    assert summary["status"] == NOT_ENOUGH_DATA and "map50" not in summary and "recall" not in summary
    assert summary["n"] == {"images": 19, "instances": 19} and summary["floor"] == 10
    assert [(item["class"], item["instances"], item["enough"]) for item in summary["classes"]] == [
        ("a", 9, False),
        ("b", 10, True),
    ]
    short, kept = summary["classes"]
    assert "ap50" not in short and "recall" not in short  # below the floor: only the counts
    assert kept["ap50"]["value"] == pytest.approx(1.0) and kept["recall"]["value"] == pytest.approx(1.0)
    assert "curve" not in summary and len(measured.images) == 19  # the errors view still has every image


def test_a_learned_class_with_no_box_kept_to_measure_is_listed_and_withholds_the_headline():
    only_a = [image for image in two_classes(refs_a=10, found_a=10) if image.image_id.startswith("a")]
    summary = measure_boxes(only_a, classes=["a", "c"]).summary
    assert summary["status"] == NOT_ENOUGH_DATA and "map50" not in summary
    assert [(item["class"], item["instances"], item["enough"]) for item in summary["classes"]] == [
        ("a", 10, True),
        ("c", 0, False),
    ]
    assert measure_boxes(only_a, classes=["a"]).summary["status"] == MEASURED


def test_without_reference_boxes():
    summary = measure_boxes([ImageBoxes("a", [], [Detection("c", BOX, 0.9)])]).summary
    assert summary["status"] == NO_REFERENCE and summary["n"] == {"images": 1, "instances": 0}
    assert measure_boxes([]).summary["status"] == NO_REFERENCE


def test_the_measure_is_made_on_the_capped_subset():
    images = [
        ImageBoxes(f"i{number}", [Reference("c", BOX)], [Detection("c", BOX, 0.9)] if number % 2 else [])
        for number in range(40)
    ]
    summary = measure_boxes(images, cap=20, resamples=50).summary
    assert summary["n"]["images"] == 20 and summary["subset"] == {"total": 40, "used": 20, "cap": 20}
    assert measure_boxes(images, cap=None, resamples=50).summary["n"]["images"] == 40


def test_a_subset_chosen_before_predicting_gives_the_same_measure():
    """Measure again chooses first and predicts the chosen images alone: same images, numbers and record."""
    images = two_classes(found_a=12, refs_a=30, groups=True)
    before = measure_boxes(images, cap=15, resamples=100)
    unpredicted = [replace(image, predictions=[]) for image in images]
    chosen = choose_subset(unpredicted, 15)
    assert (chosen.total, chosen.cap) == (40, 15) and chosen.ids == [
        image.image_id for image in evaluation_subset(images, 15)
    ]
    predicted = [image for image in images if image.image_id in chosen.ids]
    after = measure_boxes(predicted, cap=15, resamples=100, chosen_from=chosen.total)
    assert {row["class"]: "ap50" in row for row in after.summary["classes"]} == {"a": True, "b": False}
    assert after.summary == before.summary and after.images == before.images
    assert after.summary["subset"] == {"total": 40, "used": 15, "cap": 15}
    unanswered = measure_boxes(predicted[1:], cap=15, resamples=100, chosen_from=chosen.total)
    assert unanswered.summary["subset"] == {"total": 40, "used": 14, "cap": 15}  # not chosen again
    assert choose_subset(unpredicted[:10], 15).ids == [image.image_id for image in images[:10]]


def test_the_errors_of_each_image():
    """One image with a hit, a false positive, a low-score prediction (hidden) and a miss."""
    far = [500.0, 0.0, 20.0, 10.0]
    image = ImageBoxes(
        "x",
        [Reference("c", BOX), Reference("c", far), Reference("d", BOX)],
        [
            Detection("c", [0.0, 0.0, 10.0, 10.0], 0.9),  # IoU 0.5 with the first box: a hit
            Detection("c", [200.0, 0.0, 20.0, 10.0], 0.8),  # nothing there: a false positive
            Detection("c", far, 0.1),  # would be a hit, but under the score threshold
        ],
    )
    rest = [
        ImageBoxes(f"r{number}", [Reference("c", BOX)], [Detection("c", BOX, 0.9)]) for number in range(10)
    ]
    rest += [
        ImageBoxes(f"d{number}", [Reference("d", BOX)], [Detection("d", BOX, 0.9)]) for number in range(10)
    ]
    entry = measure_boxes([image, *rest]).images[0]
    assert entry["image_id"] == "x"
    assert entry["matches"] == [{"class": "c", "prediction": 0, "score": 0.9, "reference": 0, "iou": 0.5}]
    assert entry["unmatched_predictions"] == [{"class": "c", "prediction": 1, "score": 0.8}]
    assert entry["unmatched_references"] == [{"class": "c", "reference": 1}, {"class": "d", "reference": 2}]
    assert measure_boxes([image, *rest]).images[1]["unmatched_references"] == []


def stratified_images(total: int) -> list[ImageBoxes]:
    """Give ``total`` images: most have class ``common``, one in ten ``rare``, one in 50 has no box."""
    images = []
    for number in range(total):
        label = "rare" if number % 10 == 0 else "common"
        references = [] if number % 50 == 1 else [Reference(label, BOX)]
        images.append(ImageBoxes(f"image-{number}", references, []))
    return images


def test_a_small_reference_is_not_capped():
    images = stratified_images(30)
    assert evaluation_subset(images, 30) == images and evaluation_subset(images, None) == images


def test_the_subset_is_stratified_and_frozen():
    images = stratified_images(1000)
    subset = evaluation_subset(images, 300)
    assert len(subset) == 300
    classes = [item.references[0].label if item.references else "" for item in subset]
    assert classes.count("rare") == 30 and classes.count("") == 6  # their share of 300
    assert [item.image_id for item in subset] == [
        item.image_id for item in images if item.image_id in {s.image_id for s in subset}
    ]  # the order given is kept
    shuffled = list(np.random.default_rng(1).permutation(np.array(images, dtype=object)))
    assert {item.image_id for item in evaluation_subset(shuffled, 300)} == {item.image_id for item in subset}
    assert {item.image_id for item in evaluation_subset(images, 300, seed=7)} != {
        item.image_id for item in subset
    }


def test_a_rare_class_keeps_at_least_one_image():
    images = [ImageBoxes(f"c{number}", [Reference("common", BOX)], []) for number in range(2000)]
    images.append(ImageBoxes("only", [Reference("unique", BOX)], []))
    assert "only" in {item.image_id for item in evaluation_subset(images, 300)}


def test_the_quotas_add_up_to_the_cap():
    assert quotas({"a": 600, "b": 300, "c": 100}, 100) == {"a": 60, "b": 30, "c": 10}
    assert sum(quotas({"a": 1000, "b": 1, "c": 1, "d": 1}, 10).values()) == 10
    assert quotas({"a": 1000, "b": 1, "c": 1, "d": 1}, 10)["b"] == 1
    assert sum(quotas({"a": 7, "b": 7, "c": 7}, 10).values()) == 10
    few = quotas({"a": 5, "b": 5, "c": 5, "": 5}, 3)  # more strata than images: the rarest first, "" last
    assert few == {"a": 1, "b": 1, "c": 1, "": 0}


def simulated(rng: np.random.Generator, count: int, start: int = 0) -> list[ImageBoxes]:
    """Give images with one box each: found 7 times in 10, with a false positive 5 times in 10."""
    images = []
    for number in range(count):
        predictions = []
        if rng.random() < 0.7:
            predictions.append(Detection("c", BOX, float(rng.random())))
        if rng.random() < 0.5:
            predictions.append(Detection("c", [500.0, 0.0, 20.0, 10.0], float(rng.random())))
        images.append(ImageBoxes(f"s{start + number}", [Reference("c", BOX)], predictions))
    return images


def test_the_interval_reflects_the_sampling_spread():
    """Monte Carlo: over 60 runs on 100 images the bootstrap interval is as wide as the real spread of mAP50.

    The AP of a small sample is a little high (its precision envelope keeps the best precision it sees), so
    the interval describes how much the value moves from sample to sample, not that bias. The test checks the
    two things the interval promises: the typical interval is about as wide as the spread of the values (the
    standard error read from it is within 25% of the real one) and it holds the average value in most runs.
    """
    rng = np.random.default_rng(0)
    runs = [
        measure_boxes(simulated(rng, 100, 10_000 * (run + 1)), cap=None, resamples=100).summary["map50"]
        for run in range(60)
    ]
    values = np.array([item["value"] for item in runs])
    error = np.mean([(item["high"] - item["low"]) / (2 * 1.96) for item in runs])
    assert 0.75 < error / values.std() < 1.25
    covered = np.mean([item["low"] <= values.mean() <= item["high"] for item in runs])
    assert covered > 0.85


def incomplete(images: list[ImageBoxes], keep: int) -> list[ImageBoxes]:
    """The same images, only the first ``keep`` with a reference that lists every object."""
    return [
        ImageBoxes(image.image_id, image.references, image.predictions, image.group, index < keep)
        for index, image in enumerate(images)
    ]


def test_precision_counts_only_the_images_whose_reference_lists_every_object():
    images = two_classes()
    images[0] = ImageBoxes("x", [Reference("a", BOX)], [Detection("a", BOX, 0.9), Detection("b", BOX, 0.9)])
    full = measure_boxes(images, resamples=50).summary
    assert full["complete"] == {"images": 20, "of": 20} and full["precision"]["value"] < 1.0
    none = measure_boxes(incomplete(images, 0), resamples=50).summary
    assert none["complete"] == {"images": 0, "of": 20} and none["precision"] is None and none["curve"] is None
    assert none["recall"] == full["recall"]  # recall uses every image
    first = images[0]
    some = [ImageBoxes(first.image_id, first.references, first.predictions, None, False), *images[1:]]
    summary = measure_boxes(some, resamples=50).summary  # the extra box is on the image that is not complete
    assert summary["precision"]["value"] == pytest.approx(1.0) and summary["complete"]["images"] == 19


def test_few_boxes_are_a_small_sample():
    assert measure_boxes(two_classes(), resamples=20).summary["small_sample"] is True
    many = [
        ImageBoxes(f"i{n}{c}", [Reference(c, BOX)], [Detection(c, BOX, 0.9)]) for n in range(60) for c in "ab"
    ]
    summary = measure_boxes(many, cap=None, resamples=20).summary
    assert (
        all(row["instances"] >= SMALL_CLASS for row in summary["classes"])
        and summary["small_sample"] is False
    )


def test_the_precision_recall_curve_is_an_envelope_from_zero_to_full_recall():
    images = two_classes(found_a=5)
    curve = precision_recall_curve(match_dataset(images), np.ones(len(images), dtype=bool), points=11)
    assert curve is not None and curve["recall"][0] == 0.0 and curve["recall"][-1] == 1.0
    assert curve["precision"][:8] == [1.0] * 8  # 15 of the 20 boxes are found, all right
    assert curve["precision"][-1] == 0.0  # full recall is never reached
    assert all(a >= b for a, b in zip(curve["precision"], curve["precision"][1:], strict=False))
    assert precision_recall_curve(match_dataset(images), np.zeros(len(images), dtype=bool)) is None


def test_the_curve_reads_the_precision_at_the_exact_recall_points():
    boxes = [[10.0 * number, 0.0, 5.0, 5.0] for number in range(101)]
    hits = [Detection("a", boxes[number], 1.0 - number / 1000) for number in range(35)]
    extra = [Detection("a", boxes[100], 0.6)]  # one false positive right after the 35th hit
    rest = [Detection("a", boxes[number], 0.5 - number / 1000) for number in range(35, 100)]
    image = ImageBoxes("i", [Reference("a", box) for box in boxes[:100]], hits + extra + rest)
    curve = precision_recall_curve(match_dataset([image]), np.ones(1, dtype=bool))
    assert curve is not None and curve["recall"][35] == 0.35 and curve["precision"][35] == 1.0


def test_difficult_reference_boxes_are_left_out_and_counted():
    images = two_classes(found_a=10)
    hard = Reference("a", [200.0, 0.0, 20.0, 10.0], difficult=True)
    images.append(ImageBoxes("hard1", [hard], []))  # a miss that is not counted
    images.append(ImageBoxes("hard2", [hard], [Detection("a", hard.bbox, 0.9)]))  # not a false alarm
    summary = measure_boxes(images).summary
    assert summary["left_out"] == 2
    assert summary["n"] == {"images": 22, "instances": 20}
    classes = {item["class"]: item for item in summary["classes"]}
    assert classes["a"]["instances"] == 10 and classes["a"]["recall"]["value"] == 1.0
    assert classes["a"]["precision"]["value"] == 1.0
    assert summary["precision"]["value"] == 1.0 and summary["recall"]["value"] == 1.0
    assert measure_boxes(two_classes(found_a=10)).summary["left_out"] == 0


def test_the_errors_of_an_image_do_not_show_a_difficult_box_as_a_miss_nor_its_prediction_as_a_false_alarm():
    hard = Reference("a", BOX, difficult=True)
    images = [ImageBoxes("x", [hard, Reference("a", [100.0, 0.0, 20.0, 10.0])], [Detection("a", BOX, 0.9)])]
    [entry] = image_matches(images, match_dataset(images))
    assert entry["matches"] == [] and entry["unmatched_predictions"] == []
    assert entry["unmatched_references"] == [{"class": "a", "reference": 1}]
