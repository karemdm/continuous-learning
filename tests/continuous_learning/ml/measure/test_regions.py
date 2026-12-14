"""Tests of the semantic segmentation measure: worked numbers, floor, interval, ignored background, views."""

import numpy as np
import pytest

from continuous_learning.ml.measure.boxes import choose_subset
from continuous_learning.ml.measure.masks import MaskIndex, MaskLabel
from continuous_learning.ml.measure.measure import MEASURED, NO_REFERENCE, NOT_ENOUGH_DATA
from continuous_learning.ml.measure.regions import (
    BACKGROUND,
    ImageRegions,
    agreement_map,
    class_map,
    confusion,
    difficult_pixels,
    mean_of,
    measure_regions,
    reference_from_objects,
    scores,
)
from continuous_learning.ml.segmentation.mask_matching import MaskReference

REF = np.array([[0, 0, 1, 1], [0, -1, 1, -1]], dtype=np.int64)
PRED = np.array([[0, 1, 1, 1], [0, 0, -1, -1]], dtype=np.int64)
CLASSES = ["a", "b"]


def worked(name: str, complete: bool = True) -> tuple[MaskIndex, ImageRegions]:
    return MaskIndex(name, [MaskLabel("a"), MaskLabel("b")], None, complete), ImageRegions(name, REF, PRED)


def many(count: int, complete: bool = True) -> tuple[list[MaskIndex], dict[str, ImageRegions]]:
    pairs = [worked(f"w{number}", complete) for number in range(count)]
    return [pair[0] for pair in pairs], {pair[1].image_id: pair[1] for pair in pairs}


def naive_iou(reference: np.ndarray, predicted: np.ndarray, label: int) -> float:
    """Independent count, pixel by pixel in pure Python."""
    inside = both = 0
    for ref_row, pred_row in zip(reference.tolist(), predicted.tolist(), strict=True):
        for ref, pred in zip(ref_row, pred_row, strict=True):
            both += ref == label and pred == label
            inside += ref == label or pred == label
    return both / inside if inside else float("nan")


def test_worked_scores() -> None:
    counts = confusion(ImageRegions("w", REF, PRED), 3, True).astype(np.float64)
    iou, dice, accuracy = scores(counts)
    assert iou.tolist() == [0.5, 0.5]  # a: 2 / (2 + 1 + 1), b: 2 / (2 + 1 + 1), worked by hand
    assert dice == pytest.approx([2 / 3, 2 / 3])
    assert accuracy == pytest.approx(5 / 8)  # 2 + 2 + 1 background pixels right of 8


def test_random_maps_match_the_naive_count() -> None:
    rng = np.random.default_rng(5)
    reference = rng.integers(-1, 3, (20, 30)).astype(np.int64)
    predicted = rng.integers(-1, 3, (20, 30)).astype(np.int64)
    iou, _, _ = scores(confusion(ImageRegions("r", reference, predicted), 4, True).astype(np.float64))
    for label in range(3):
        assert iou[label] == pytest.approx(naive_iou(reference, predicted, label))


def test_class_map_takes_the_argmax_and_the_threshold() -> None:
    probabilities = np.array([[[0.9, 0.2], [0.4, 0.1]], [[0.05, 0.7], [0.3, 0.1]]])
    assert class_map(probabilities).tolist() == [[0, 1], [BACKGROUND, BACKGROUND]]
    assert class_map(probabilities, 0.3).tolist() == [[0, 1], [0, BACKGROUND]]


def test_agreement_map_codes() -> None:
    assert agreement_map(REF, PRED).tolist() == [[1, 4, 1, 1], [1, 2, 3, 0]]
    with pytest.raises(ValueError, match="same size"):
        agreement_map(REF, PRED[:1])


def test_confusion_refuses_bad_input() -> None:
    with pytest.raises(ValueError, match="same size"):
        confusion(ImageRegions("x", REF, PRED[:1]), 3, True)
    with pytest.raises(ValueError, match="unknown class"):
        confusion(ImageRegions("x", REF, PRED + 5), 3, True)


def test_background_of_an_incomplete_reference_is_ignored() -> None:
    full = confusion(ImageRegions("x", REF, PRED), 3, True)
    open_ = confusion(ImageRegions("x", REF, PRED), 3, False)
    assert full[2].sum() == 2
    assert open_[2].sum() == 0
    assert (open_[:2] == full[:2]).all()
    iou, _, _ = scores(open_.astype(np.float64))
    assert iou.tolist() == [
        pytest.approx(2 / 3),
        0.5,
    ]  # the extra pixel of a over the open area is not a miss


def test_mean_of_leaves_out_nan() -> None:
    assert mean_of(np.array([[1.0, np.nan, 0.0], [np.nan, np.nan, np.nan]])).tolist()[0] == 0.5
    assert np.isnan(mean_of(np.array([[np.nan, np.nan]]))[0])


def test_measured_with_interval() -> None:
    index, loaded = many(12)
    result = measure_regions(index, lambda name: loaded[name], CLASSES, resamples=100)
    summary = result.summary
    assert summary["status"] == MEASURED
    assert summary["n"] == {"images": 12, "pixels": 12 * 6}
    assert summary["miou"]["value"] == 0.5
    assert summary["dice"]["value"] == pytest.approx(0.6667, abs=1e-4)
    assert summary["pixel_accuracy"]["value"] == 0.625
    assert summary["complete"] == {"images": 12, "of": 12}
    row = summary["classes"][0]
    assert row == {
        "class": "a",
        "images": 12,
        "pixels": 36,
        "enough": True,
        # every image gives the same IoU, so no draw varies: the Wilson interval of 0.5 on the 12 groups
        "iou": {"value": 0.5, "low": 0.2538, "high": 0.7462, "bound": "wilson"},
        "dice": row["dice"],
    }
    assert summary["small_sample"] is True


def test_interval_moves_with_the_images_and_is_seeded() -> None:
    index, loaded = many(12)
    good = ImageRegions("w0", REF, REF)
    loaded["w0"] = good
    loaded["w1"] = good
    first = measure_regions(index, lambda name: loaded[name], CLASSES, resamples=200).summary
    again = measure_regions(index, lambda name: loaded[name], CLASSES, resamples=200).summary
    assert first == again
    miou = first["miou"]
    assert miou["low"] < miou["value"] < miou["high"]
    other = measure_regions(index, lambda name: loaded[name], CLASSES, resamples=200, seed=4).summary
    assert other["seed"] == 4
    assert other["miou"]["value"] == miou["value"]


def test_not_enough_data_keeps_the_classes_that_have_enough() -> None:
    index, loaded = many(12)
    index = [
        MaskIndex(item.image_id, item.references if number < 3 else [MaskLabel("a")])
        for number, item in enumerate(index)
    ]
    summary = measure_regions(index, lambda name: loaded[name], CLASSES).summary
    assert summary["status"] == NOT_ENOUGH_DATA
    assert "miou" not in summary
    rows = {row["class"]: row for row in summary["classes"]}
    assert rows["a"]["enough"] is True
    assert "iou" in rows["a"]
    assert rows["b"]["images"] == 3
    assert rows["b"]["enough"] is False
    assert "iou" not in rows["b"]


def test_no_reference_regions() -> None:
    blank = np.full((2, 2), BACKGROUND, dtype=np.int64)
    result = measure_regions([MaskIndex("x", [])], lambda name: ImageRegions(name, blank, blank), CLASSES)
    assert result.summary["status"] == NO_REFERENCE
    assert result.images == []
    empty = measure_regions([], lambda name: ImageRegions(name, blank, blank), CLASSES)
    assert empty.summary["n"] == {"images": 0, "pixels": 0}


def test_views_list_the_worst_images_first_with_their_pixels() -> None:
    index, loaded = many(11)
    loaded["w3"] = ImageRegions("w3", REF, REF)
    loaded["w7"] = ImageRegions("w7", REF, np.full_like(REF, BACKGROUND))
    images = measure_regions(index, lambda name: loaded[name], CLASSES).images
    assert len(images) == 11
    assert images[0]["image_id"] == "w7"
    assert images[0]["iou"] == 0.0
    assert images[-1]["image_id"] == "w3"
    assert images[-1]["iou"] == 1.0
    assert images[1]["classes"] == [
        {"class": "a", "tp": 2, "fp": 1, "fn": 1},
        {"class": "b", "tp": 2, "fp": 1, "fn": 1},
    ]


def test_a_large_reference_is_capped_and_streamed() -> None:
    index, loaded = many(12)
    read: list[str] = []

    def load(name: str) -> ImageRegions:
        read.append(name)
        return loaded[name]

    result = measure_regions(index, load, CLASSES, cap=6)
    assert result.summary["subset"] == {"total": 12, "used": 6, "cap": 6}
    assert len(read) == 6
    assert len(set(read)) == 6


def varied(count: int) -> tuple[list[MaskIndex], dict[str, ImageRegions]]:
    """Give ``count`` images with random reference and predicted maps, three to a group."""
    rng = np.random.default_rng(5)
    index: list[MaskIndex] = []
    loaded: dict[str, ImageRegions] = {}
    for number in range(count):
        name = f"v{number}"
        reference, predicted = rng.integers(-1, 2, size=(2, 4, 5))
        shown = sorted({int(value) for value in reference.flat if value >= 0})
        index.append(MaskIndex(name, [MaskLabel(CLASSES[value]) for value in shown], f"g{number // 3}"))
        loaded[name] = ImageRegions(name, reference, predicted)
    return index, loaded


def test_a_subset_chosen_before_predicting_gives_the_same_measure() -> None:
    index, loaded = varied(30)
    before = measure_regions(index, lambda name: loaded[name], CLASSES, cap=12, resamples=100)
    chosen = choose_subset(index, 12)
    kept = [item for item in index if item.image_id in chosen.ids]
    after = measure_regions(
        kept, lambda name: loaded[name], CLASSES, cap=12, resamples=100, chosen_from=chosen.total
    )
    assert after.summary["status"] == MEASURED and after.summary["miou"] == before.summary["miou"]
    assert after.summary == before.summary and after.images == before.images
    assert after.summary["subset"] == {"total": 30, "used": 12, "cap": 12}


def test_unknown_source_is_refused() -> None:
    with pytest.raises(ValueError, match="source"):
        measure_regions([], lambda name: ImageRegions(name, REF, PRED), CLASSES, source="guess")


def test_reference_from_objects_is_the_union_by_class() -> None:
    left = np.zeros((2, 4), dtype=bool)
    left[:, :2] = True
    middle = np.zeros((2, 4), dtype=bool)
    middle[:, 1:3] = True
    objects = [
        MaskReference("b", middle),
        MaskReference("a", left),
        MaskReference("a", left[::-1]),
        MaskReference("z", left),
    ]
    found = reference_from_objects(objects, CLASSES, (2, 4))
    assert found.tolist() == [[0, 1, 1, -1], [0, 1, 1, -1]]  # b comes later than a: it takes the overlap
    with pytest.raises(ValueError, match="same size"):
        reference_from_objects([MaskReference("a", left)], CLASSES, (3, 4))


def test_the_pixels_under_a_difficult_object_are_not_counted() -> None:
    ignore = np.array([[False, False, True, True], [False, False, True, False]])
    whole = confusion(ImageRegions("w", REF, PRED), 3, True)
    kept = confusion(ImageRegions("w", REF, PRED, ignore), 3, True)
    assert whole.sum() == 8 and kept.sum() == 5
    assert kept[1].sum() == 0  # the class b only had pixels under the difficult object
    assert (whole - kept).sum() == 3


def test_difficult_pixels_join_the_masks_flagged_difficult() -> None:
    first, second = np.zeros((2, 4), dtype=bool), np.zeros((2, 4), dtype=bool)
    first[0, 0] = second[1, 3] = True
    found = difficult_pixels([MaskReference("a", first), MaskReference("b", second, True)], (2, 4))
    assert found.sum() == 1 and bool(found[1, 3])


def test_a_class_shown_only_by_difficult_objects_is_not_present_and_the_objects_are_counted_as_left_out() -> (
    None
):
    index = MaskIndex("w", [MaskLabel("a"), MaskLabel("b", True)], None, True)
    ignore = REF == 1
    found = measure_regions([index], lambda _: ImageRegions("w", REF, PRED, ignore), CLASSES, cap=None)
    classes = {row["class"]: row for row in found.summary["classes"]}
    assert (classes["a"]["images"], classes["b"]["images"], classes["b"]["pixels"]) == (1, 0, 0)
    assert found.summary["left_out"] == 1
