"""Tests of the instance segmentation measure: worked numbers, interval, floor, subset, streaming, views."""

import pytest
from tests.continuous_learning.ml.segmentation.test_mask_matching import coco_ap50, rect

from continuous_learning.ml.detection.box_matching import IOU_THRESHOLDS
from continuous_learning.ml.measure.boxes import choose_subset
from continuous_learning.ml.measure.masks import (
    CHECK_SET,
    MaskIndex,
    MaskLabel,
    measure_instance_masks,
)
from continuous_learning.ml.measure.measure import MEASURED, NO_REFERENCE, NOT_ENOUGH_DATA
from continuous_learning.ml.segmentation.mask_matching import (
    ImageMasks,
    MaskPrediction,
    MaskReference,
    mask_iou_matrix,
)

TRUTH = rect(0, 0, 4, 4)


def fixture(groups: bool = False) -> tuple[list[MaskIndex], dict[str, ImageMasks]]:
    """Class ``a``: 12 masks, 8 found exactly, 2 found with IoU 0.6, 2 missed. Class ``b``: 3 masks."""
    index: list[MaskIndex] = []
    loaded: dict[str, ImageMasks] = {}
    for number in range(12):
        name = f"a{number}"
        found = (
            [MaskPrediction("a", TRUTH, 0.9)]
            if number < 8
            else [MaskPrediction("a", rect(1, 0, 4, 4), 0.8)]
            if number < 10
            else []
        )
        group = f"g{number // 4}" if groups else None
        loaded[name] = ImageMasks(name, [MaskReference("a", TRUTH)], found, group)
        index.append(MaskIndex(name, [MaskLabel("a")], group))
    for number in range(3):
        name = f"b{number}"
        loaded[name] = ImageMasks(name, [MaskReference("b", TRUTH)], [MaskPrediction("b", TRUTH, 0.9)])
        index.append(MaskIndex(name, [MaskLabel("b")]))
    return index, loaded


def test_not_enough_data_keeps_the_classes_that_have_enough() -> None:
    index, loaded = fixture()
    result = measure_instance_masks(index, lambda name: loaded[name])
    summary = result.summary
    assert summary["status"] == NOT_ENOUGH_DATA
    assert "map50" not in summary
    assert summary["n"] == {"images": 15, "instances": 15}
    rows = {row["class"]: row for row in summary["classes"]}
    assert rows["b"] == {"class": "b", "images": 3, "instances": 3, "enough": False}
    assert rows["a"]["ap50"]["value"] == pytest.approx(84 / 101, abs=1e-4)  # recall 10/12: 84 points of 101
    assert rows["a"]["recall"]["value"] == pytest.approx(10 / 12, abs=1e-4)
    assert rows["a"]["precision"]["value"] == pytest.approx(1.0)
    assert summary["small_sample"] is True


def test_measured_with_interval_and_seed() -> None:
    index, loaded = fixture(groups=True)
    only_a = [item for item in index if item.image_id.startswith("a")]
    first = measure_instance_masks(only_a, lambda name: loaded[name], resamples=200)
    again = measure_instance_masks(only_a, lambda name: loaded[name], resamples=200)
    assert first.summary == again.summary
    summary = first.summary
    assert summary["status"] == MEASURED
    assert summary["n"] == {"images": 12, "instances": 12}
    assert summary["groups"] == 3
    map50 = summary["map50"]
    assert map50["value"] == pytest.approx(84 / 101, abs=1e-4)
    assert map50["low"] <= map50["value"] <= map50["high"]
    assert summary["curve"] is not None
    other = measure_instance_masks(only_a, lambda name: loaded[name], resamples=200, seed=3, source=CHECK_SET)
    assert other.summary["source"] == CHECK_SET
    assert other.summary["seed"] == 3


@pytest.mark.parametrize(
    ("hits", "recall"),
    [
        ([("hit", 0.9), ("miss", 0.5)], 1 / 12),  # one hit ranked first: AP50 9/101, close to the recall
        ([("miss", 0.9), ("miss", 0.8), ("hit", 0.7)], 1 / 12),  # a hit ranked last: AP50 under the recall
        ([("hit", 0.9), ("hit", 0.1)], 1 / 12),  # a hit under the score threshold: AP50 over the recall
    ],
)
def test_class_recall_is_its_own_number_next_to_the_coco_ap50(
    hits: list[tuple[str, float]], recall: float
) -> None:
    images = [
        ImageMasks(
            f"i{number}",
            [MaskReference("a", TRUTH)],
            [
                MaskPrediction("a", TRUTH if kind == "hit" else rect(5, 5, 4, 4), score)
                for kind, score in hits[number : number + 1]
            ],
        )
        for number in range(12)
    ]
    by_id = {image.image_id: image for image in images}
    index = [MaskIndex(image.image_id, [MaskLabel("a")]) for image in images]
    row = measure_instance_masks(index, by_id.__getitem__, resamples=50).summary["classes"][0]
    assert row["ap50"]["value"] == pytest.approx(coco_ap50(images, "a"), abs=1e-4)
    assert row["recall"]["value"] == pytest.approx(recall, abs=1e-4)


def test_a_learned_class_with_no_reference_mask_withholds_the_headline() -> None:
    index, loaded = fixture()
    only_a = [item for item in index if item.image_id.startswith("a")]
    summary = measure_instance_masks(
        only_a, lambda name: loaded[name], resamples=50, classes=["a", "c"]
    ).summary
    assert summary["status"] == NOT_ENOUGH_DATA and "map50" not in summary
    assert summary["classes"][-1] == {"class": "c", "images": 0, "instances": 0, "enough": False}


def test_mask_map50_95_averages_the_iou_thresholds() -> None:
    index, loaded = fixture(groups=True)
    only_a = [item for item in index if item.image_id.startswith("a")]
    summary = measure_instance_masks(only_a, lambda name: loaded[name], resamples=50).summary
    partial = float(mask_iou_matrix([rect(1, 0, 4, 4)], [TRUTH])[0, 0])
    loose = sum(1 for threshold in IOU_THRESHOLDS if partial >= threshold)  # the two partial masks count
    expected = (loose * 84 + (len(IOU_THRESHOLDS) - loose) * 67) / (101 * len(IOU_THRESHOLDS))
    strict = summary["map50_95"]
    assert 0 < loose < len(IOU_THRESHOLDS)
    assert (
        strict["value"] == pytest.approx(expected, abs=1e-4) and strict["value"] < summary["map50"]["value"]
    )
    assert strict["low"] <= strict["value"] <= strict["high"]
    row = summary["classes"][0]
    assert row["ap50_95"]["value"] == pytest.approx(expected, abs=1e-4)
    assert summary["primary"] == "map50" and summary["iou"] == 0.5


def test_views_list_the_worst_images_first() -> None:
    index, loaded = fixture()
    images = measure_instance_masks(index, lambda name: loaded[name]).images
    assert len(images) == 15
    assert {item["image_id"] for item in images[:2]} == {"a10", "a11"}  # missed objects: IoU 0
    first = images[0]
    assert first["iou"] == 0.0
    assert first["unmatched_references"] == [{"class": "a", "reference": 0}]
    shifted = next(item for item in images if item["image_id"] == "a8")
    assert shifted["iou"] == pytest.approx(0.6)
    assert shifted["matches"][0]["iou"] == pytest.approx(0.6)
    exact = next(item for item in images if item["image_id"] == "a0")
    assert exact["iou"] == 1.0


def test_precision_is_left_out_without_complete_images() -> None:
    index, loaded = fixture()
    only_a = [MaskIndex(item.image_id, item.references, item.group, False) for item in index[:12]]
    summary = measure_instance_masks(only_a, lambda name: loaded[name]).summary
    assert summary["complete"] == {"images": 0, "of": 12}
    assert summary["precision"] is None
    assert summary["curve"] is None
    assert summary["recall"]["value"] == pytest.approx(10 / 12, abs=1e-4)


def test_no_reference_masks() -> None:
    index = [MaskIndex("x", [])]
    loaded = {"x": ImageMasks("x", [], [MaskPrediction("a", TRUTH, 0.9)])}
    result = measure_instance_masks(index, lambda name: loaded[name])
    assert result.summary["status"] == NO_REFERENCE
    assert result.images == []


def test_a_large_reference_is_capped_and_streamed() -> None:
    index, loaded = fixture()
    only_a = [item for item in index if item.image_id.startswith("a")]
    read: list[str] = []

    def load(name: str) -> ImageMasks:
        read.append(name)
        return loaded[name]

    result = measure_instance_masks(only_a, load, cap=6)
    assert result.summary["subset"] == {"total": 12, "used": 6, "cap": 6}
    assert len(read) == 6
    assert len(set(read)) == 6
    again: list[str] = []

    def load_again(name: str) -> ImageMasks:
        again.append(name)
        return loaded[name]

    measure_instance_masks(list(reversed(only_a)), load_again, cap=6)
    assert sorted(again) == sorted(read)  # the same subset whatever the order


def test_a_subset_chosen_before_predicting_gives_the_same_measure() -> None:
    index, loaded = fixture(groups=True)
    only_a = [item for item in index if item.image_id.startswith("a")]
    before = measure_instance_masks(only_a, lambda name: loaded[name], cap=11, resamples=100)
    chosen = choose_subset(only_a, 11)
    kept = [item for item in only_a if item.image_id in chosen.ids]
    after = measure_instance_masks(
        kept, lambda name: loaded[name], cap=11, resamples=100, chosen_from=chosen.total
    )
    assert after.summary["status"] == MEASURED and after.summary["map50"] == before.summary["map50"]
    assert after.summary == before.summary and after.images == before.images
    assert after.summary["subset"] == {"total": 12, "used": 11, "cap": 11}


def test_unknown_source_is_refused() -> None:
    with pytest.raises(ValueError, match="source"):
        measure_instance_masks([], lambda name: ImageMasks(name, [], []), source="guess")


def test_difficult_masks_are_left_out_of_n_the_misses_and_the_views() -> None:
    index, loaded = fixture()
    extra = rect(6, 6, 3, 3)
    loaded["a0"] = ImageMasks(
        "a0",
        [MaskReference("a", TRUTH), MaskReference("a", extra, True)],
        [MaskPrediction("a", TRUTH, 0.9), MaskPrediction("a", extra, 0.8)],
    )
    loaded["a11"] = ImageMasks("a11", [MaskReference("a", TRUTH, difficult=True)], [])  # a miss, left out
    result = measure_instance_masks(index, lambda name: loaded[name])
    assert result.summary["left_out"] == 2
    assert result.summary["n"] == {
        "images": 15,
        "instances": 14,
    }  # a11's only mask is left out; a0's extra one never counted
    views = {view["image_id"]: view for view in result.images}
    assert views["a0"]["unmatched_predictions"] == [] and views["a0"]["unmatched_references"] == []
    assert views["a11"]["unmatched_references"] == [] and views["a11"]["iou"] is None
