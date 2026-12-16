"""Tests of the mask matching: IoU against an independent decoder, hand-worked AP, streaming, errors."""

from collections.abc import Iterator

import numpy as np
import pytest

from continuous_learning.labeling.shapes.mask_pixels import iou as shape_iou
from continuous_learning.ml.detection.box_matching import IGNORED, IOU_THRESHOLDS, UNMATCHED, summarize
from continuous_learning.ml.segmentation.mask_matching import (
    CHUNK,
    ImageMasks,
    MaskPrediction,
    MaskReference,
    mask_iou_matrix,
    match_masks,
)

SIZE = (10, 10)


def rect(x: int, y: int, w: int, h: int, size: tuple[int, int] = SIZE) -> np.ndarray:
    mask = np.zeros(size, dtype=bool)
    mask[y : y + h, x : x + w] = True
    return mask


def pixels(mask: np.ndarray) -> set[tuple[int, int]]:
    """Independent decoder: the set of the coordinates of the pixels, counted in pure Python."""
    return {(int(y), int(x)) for y, x in zip(*np.nonzero(mask), strict=True)}


def naive_iou(first: np.ndarray, second: np.ndarray) -> float:
    one, two = pixels(first), pixels(second)
    return len(one & two) / len(one | two) if one | two else 0.0


def naive_ap50(images: list[ImageMasks], label: str) -> float:
    """COCO AP at IoU 0.5 written out step by step on the sets of pixels."""
    rows: list[tuple[float, bool]] = []
    total = 0
    for image in images:
        refs = [pixels(item.mask) for item in image.references if item.label == label]
        total += len(refs)
        free = set(range(len(refs)))
        preds = sorted(
            (item for item in image.predictions if item.label == label), key=lambda item: -item.score
        )
        for item in preds:
            mine = pixels(item.mask)
            best, best_iou = -1, 0.5 - 1e-10
            for position in sorted(free):
                union = mine | refs[position]
                value = len(mine & refs[position]) / len(union)
                if value >= best_iou:
                    best, best_iou = position, value
            if best >= 0:
                free.discard(best)
            rows.append((item.score, best >= 0))
    rows.sort(key=lambda row: -row[0])
    hits = np.cumsum([row[1] for row in rows])
    precision = hits / np.arange(1, len(rows) + 1)
    recall = hits / total
    total_precision = 0.0
    for point in range(101):
        wanted = point / 100
        above = [precision[k] for k in range(len(rows)) if recall[k] >= wanted]
        total_precision += max(above) if above else 0.0
    return total_precision / 101


def test_iou_matrix_matches_the_independent_decoder() -> None:
    first = [rect(0, 0, 4, 4), rect(2, 2, 5, 3)]
    second = [rect(1, 0, 4, 4), rect(7, 7, 2, 2), rect(0, 0, 4, 4)]
    found = mask_iou_matrix(first, second)
    assert found.shape == (2, 3)
    for row, one in enumerate(first):
        for column, two in enumerate(second):
            assert found[row, column] == pytest.approx(naive_iou(one, two))
            assert found[row, column] == pytest.approx(shape_iou(one, two))
    assert found[0, 0] == pytest.approx(12 / 20)  # worked by hand: 12 shared pixels, 20 in the union


def test_iou_matrix_over_several_chunks() -> None:
    size = (300, 300)  # more pixels than one chunk
    assert size[0] * size[1] > CHUNK
    one, two = rect(0, 0, 200, 200, size), rect(100, 100, 200, 200, size)
    found = mask_iou_matrix([one], [two])
    assert found[0, 0] == pytest.approx(10_000 / 70_000)


def test_iou_matrix_edge_cases() -> None:
    assert mask_iou_matrix([], [rect(0, 0, 1, 1)]).shape == (0, 1)
    assert mask_iou_matrix([rect(0, 0, 1, 1)], []).shape == (1, 0)
    empty = np.zeros(SIZE, dtype=bool)
    assert mask_iou_matrix([empty], [empty])[0, 0] == 0.0
    with pytest.raises(ValueError, match="same size"):
        mask_iou_matrix([rect(0, 0, 1, 1)], [rect(0, 0, 1, 1, (5, 5))])


def worked_images() -> list[ImageMasks]:
    """Three reference masks of ``a``; scores .9 hit, .8 false positive, .7 hit (AP 56/101 by hand)."""
    return [
        ImageMasks(
            "i1",
            [MaskReference("a", rect(0, 0, 4, 4)), MaskReference("a", rect(6, 6, 4, 4))],
            [MaskPrediction("a", rect(0, 0, 4, 4), 0.9), MaskPrediction("a", rect(4, 4, 2, 2), 0.8)],
        ),
        ImageMasks(
            "i2", [MaskReference("a", rect(0, 0, 4, 4))], [MaskPrediction("a", rect(0, 0, 4, 4), 0.7)]
        ),
    ]


def test_worked_average_precision() -> None:
    found = match_masks(worked_images())
    row = summarize(found.classes).classes[0]
    assert row.ap50 == pytest.approx((34 * 1.0 + 33 * 2 / 3) / 101)  # 56/101, worked by hand
    assert (row.images, row.instances) == (2, 3)
    assert row.ap50 == pytest.approx(naive_ap50(worked_images(), "a"))


def test_pairs_misses_and_best() -> None:
    found = match_masks(worked_images(), score_threshold=0.5)
    assert found.image_ids == ["i1", "i2"]
    assert found.pairs[0] == [("a", 0, 0, 1.0), ("a", 1, UNMATCHED, 0.0)]
    assert found.misses == [[("a", 1)], []]
    assert found.best == [[1.0, 0.0], [1.0]]
    assert found.scores == [[0.9, 0.8], [0.7]]


def test_a_duplicate_is_a_false_positive_and_best_counts_the_score() -> None:
    mask = rect(0, 0, 4, 4)
    image = ImageMasks(
        "d",
        [MaskReference("a", mask)],
        [MaskPrediction("a", mask, 0.9), MaskPrediction("a", rect(0, 0, 4, 3), 0.6)],
    )
    found = match_masks([image], score_threshold=0.95)
    assert [item[2] for item in found.pairs[0]] == [0, UNMATCHED]
    assert found.pairs[0][1][3] == 0.0  # the only reference is taken: no free mask to overlap
    assert found.best == [[0.0]]  # nothing passes the score threshold


def test_a_false_positive_keeps_its_best_iou_with_a_free_mask() -> None:
    image = ImageMasks(
        "p",
        [MaskReference("a", rect(0, 0, 4, 4))],
        [MaskPrediction("a", rect(0, 0, 4, 2), 0.9)],  # IoU 0.5, exactly the threshold: a match
    )
    assert match_masks([image]).pairs[0][0][2] == 0
    poor = ImageMasks(
        "q", [MaskReference("a", rect(0, 0, 4, 4))], [MaskPrediction("a", rect(0, 0, 4, 1), 0.9)]
    )
    pair = match_masks([poor]).pairs[0][0]
    assert pair[2] == UNMATCHED
    assert pair[3] == pytest.approx(0.25)


def test_wrong_class_never_matches() -> None:
    mask = rect(0, 0, 4, 4)
    image = ImageMasks("w", [MaskReference("a", mask)], [MaskPrediction("b", mask, 0.9)])
    found = match_masks([image])
    assert [item.label for item in found.classes] == ["a", "b"]
    assert found.misses == [[("a", 0)]]


def test_labels_limit_the_classes() -> None:
    mask = rect(0, 0, 4, 4)
    image = ImageMasks(
        "l", [MaskReference("a", mask), MaskReference("b", mask)], [MaskPrediction("b", mask, 0.9)]
    )
    found = match_masks([image], labels=["b", "c"])
    assert [item.label for item in found.classes] == ["b", "c"]
    assert found.misses == [[]]
    assert found.classes[1].references.tolist() == [0]


def test_max_detections_keeps_the_best() -> None:
    mask = rect(0, 0, 4, 4)
    image = ImageMasks(
        "m",
        [MaskReference("a", mask)],
        [MaskPrediction("a", mask, 0.1), MaskPrediction("a", mask, 0.9)],
    )
    found = match_masks([image], max_detections=1)
    assert found.classes[0].prediction.tolist() == [1]


def test_images_are_read_one_at_a_time() -> None:
    log: list[str] = []

    def source() -> Iterator[ImageMasks]:
        for image in worked_images():
            log.append(f"read {image.image_id}")
            yield image

    seen = match_masks(source())
    assert log == ["read i1", "read i2"]
    assert len(seen.image_ids) == 2


def random_rect(rng: np.random.Generator) -> np.ndarray:
    x, y = (int(v) for v in rng.integers(0, 8, 2))
    w, h = (int(v) for v in rng.integers(1, 10 - max(x, y), 2))
    return rect(x, y, w, h)


def test_random_fixtures_match_the_naive_evaluator() -> None:
    rng = np.random.default_rng(7)
    images = []
    for number in range(12):
        refs = [
            MaskReference(str(rng.choice(["a", "b"])), random_rect(rng)) for _ in range(rng.integers(0, 4))
        ]
        preds = [
            MaskPrediction(str(rng.choice(["a", "b"])), random_rect(rng), float(rng.random()))
            for _ in range(rng.integers(0, 5))
        ]
        images.append(ImageMasks(f"r{number}", refs, preds))
    found = {row.label: row.ap50 for row in summarize(match_masks(images).classes).classes}
    assert set(found) <= {"a", "b"}
    assert found
    for label, value in found.items():
        assert value == pytest.approx(naive_ap50(images, label))


def coco_ap50(images: list[ImageMasks], label: str, thresholds: tuple[float, ...] = (0.5,)) -> float:
    """The AP at IoU 0.5 (or the mean over ``thresholds``) of the COCO API (pycocotools) on the same masks."""
    mask_api = pytest.importorskip("pycocotools.mask")
    coco_module = pytest.importorskip("pycocotools.coco")
    cocoeval = pytest.importorskip("pycocotools.cocoeval")
    truth: dict[str, list[dict[str, object]]] = {"images": [], "annotations": [], "categories": [{"id": 1}]}
    results: list[dict[str, object]] = []
    for number, image in enumerate(images, start=1):
        truth["images"].append({"id": number, "height": SIZE[0], "width": SIZE[1]})
        for item in image.references:
            if item.label == label:
                rle = mask_api.encode(np.asfortranarray(item.mask.astype(np.uint8)))
                truth["annotations"].append(
                    {
                        "id": len(truth["annotations"]) + 1,
                        "image_id": number,
                        "category_id": 1,
                        "segmentation": {"size": list(SIZE), "counts": rle["counts"].decode()},
                        "area": int(item.mask.sum()),
                        "iscrowd": 0,
                    }
                )
        for item in image.predictions:
            if item.label == label:
                rle = mask_api.encode(np.asfortranarray(item.mask.astype(np.uint8)))
                results.append(
                    {
                        "image_id": number,
                        "category_id": 1,
                        "score": item.score,
                        "segmentation": {"size": list(SIZE), "counts": rle["counts"].decode()},
                    }
                )
    reference = coco_module.COCO()
    reference.dataset = truth
    reference.createIndex()
    if not results:
        return 0.0
    found = reference.loadRes(results)
    evaluator = cocoeval.COCOeval(reference, found, "segm")
    evaluator.params.iouThrs = np.array(thresholds)
    evaluator.params.areaRng = [[0.0, 1e10]]
    evaluator.params.areaRngLbl = ["all"]
    evaluator.evaluate()
    evaluator.accumulate()
    precision = evaluator.eval["precision"][:, :, 0, 0, 2]
    return float(np.mean(np.where(precision > -1, precision, 0.0)))


def test_golden_against_the_coco_api() -> None:
    rng = np.random.default_rng(11)
    images = []
    for number in range(15):
        refs = [MaskReference("a", random_rect(rng)) for _ in range(rng.integers(1, 4))]
        preds = [
            MaskPrediction("a", random_rect(rng), float(rng.random())) for _ in range(rng.integers(0, 5))
        ]
        images.append(ImageMasks(f"c{number}", refs, preds))
    ours = summarize(match_masks(images).classes).classes[0]
    assert ours.ap50 == pytest.approx(coco_ap50(images, "a"), abs=1e-9)
    assert ours.ap50_95 == pytest.approx(coco_ap50(images, "a", IOU_THRESHOLDS), abs=1e-9)
    assert match_masks(images).classes[0].reference.shape[0] == len(IOU_THRESHOLDS)
    assert coco_ap50(worked_images(), "a") == pytest.approx(56 / 101)


def test_a_difficult_reference_mask_is_not_a_miss_and_a_prediction_on_it_is_ignored() -> None:
    near = rect(0, 0, 5, 5)
    images = [
        ImageMasks(
            "a",
            [MaskReference("c", near), MaskReference("c", rect(6, 6, 4, 4), difficult=True)],
            [
                MaskPrediction("c", near, 0.9),  # the object
                MaskPrediction("c", rect(6, 6, 4, 4), 0.8),  # only the difficult one: ignored
                MaskPrediction("c", rect(0, 5, 3, 3), 0.7),  # nothing: a false positive
            ],
        ),
        ImageMasks("b", [MaskReference("c", rect(2, 2, 3, 3), difficult=True)], []),  # no miss, no count
    ]
    found = match_masks(images)
    (match,) = found.classes
    assert match.references.tolist() == [1, 0]
    assert match.reference[0].tolist() == [0, IGNORED, UNMATCHED]
    assert match.ignored[0].tolist() == [False, True, False]
    assert [row[1] for row in found.pairs[0]] == [0, 2]  # the ignored prediction is not listed
    assert found.misses == [[], []] and found.left_out == [1, 1]
    assert found.best[0] == [pytest.approx(1.0)] and found.best[1] == []
    assert summarize(found.classes).classes[0].instances == 1


def test_a_reference_mask_flagged_difficult_counts_as_usual_when_not_left_out() -> None:
    mask = rect(0, 0, 5, 5)
    image = ImageMasks("a", [MaskReference("c", mask)], [])
    found = match_masks([image])
    assert found.misses == [[("c", 0)]] and found.left_out == [0]
