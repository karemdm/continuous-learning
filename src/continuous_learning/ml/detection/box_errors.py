"""The errors of a detector on the reference images, one kind per box, for the read-only errors view.

``measure_boxes.image_matches`` says, per image, which predictions matched a reference box at IoU 0.5 and
which did not. ``classify_errors`` gives every box that is not a match exactly one kind, in this order:

- **Duplicate**: a prediction of the class of a reference box that is already matched, overlapping it by IoU
  0.5 or more (one object answered twice; the NMS IoU of the family decides how many survive).
- **Wrong class**: a prediction over a reference box of another class that nothing matched (IoU 0.5 or more):
  the object was found and named wrong. The two boxes make one error.
- **Poor fit**: a prediction over a reference box of its class that nothing matched, with an IoU from 0.1 to
  under 0.5: the object was found but the box is off. The two boxes make one error.
- **Extra box**: any other prediction, counted only on an image whose reference lists every object
  (``complete``); elsewhere it may be a real object nobody drew, so it is not called an error.
- **Missed**: any reference box left.

``errors_page`` filters, sorts and pages them. Nothing here changes a label, a threshold or a version: looking
at a higher score threshold only hides the weaker boxes of the answers.
"""

from collections.abc import Collection, Mapping, Sequence

import numpy as np

from continuous_learning.core.storage import JsonObject
from continuous_learning.ml.detection.box_matching import ClassMatches, ImageBoxes, iou_matrix, match_dataset
from continuous_learning.ml.measure.measure_boxes import image_matches

EXTRA = "extra"
DUPLICATE = "duplicate"
WRONG_CLASS = "wrong_class"
POOR_FIT = "poor_fit"
MISSED = "missed"
KINDS = (EXTRA, DUPLICATE, WRONG_CLASS, POOR_FIT, MISSED)
MATCH_IOU = 0.5
FIT_IOU = 0.1
WORST = "worst"
MOST_MISSED = "missed"
MOST_EXTRA = "extra"
SORTS = (WORST, MOST_MISSED, MOST_EXTRA)


def overlaps(image: ImageBoxes, prediction: int) -> np.ndarray:
    """Give the IoU of one prediction with every reference box of its image.

    Args:
        image: the image.
        prediction: the position of the prediction.

    Returns:
        ``(references,)`` IoU values.
    """
    box = np.array([image.predictions[prediction].bbox], dtype=np.float64)
    truth = np.array([item.bbox for item in image.references], dtype=np.float64).reshape(-1, 4)
    found: np.ndarray = iou_matrix(box, truth)[0]
    return found


def best_partner(iou: np.ndarray, allowed: Collection[int], low: float, high: float) -> int | None:
    """Pick the reference box with the highest IoU among some, inside a range.

    Args:
        iou: the IoU of a prediction with every reference box.
        allowed: the positions that may be picked.
        low: the least IoU.
        high: the IoU it must stay under.

    Returns:
        The position, or None when no allowed box is in the range.
    """
    inside = [index for index in allowed if low <= iou[index] < high]
    return max(inside, key=lambda index: float(iou[index])) if inside else None


def classify_errors(image: ImageBoxes, found: JsonObject) -> list[JsonObject]:
    """Give each box of an image that is not a match exactly one kind of error.

    Args:
        image: the reference boxes and the predictions of the image.
        found: its entry of ``image_matches`` (``matches``, ``unmatched_predictions``,
            ``unmatched_references``).

    Returns:
        The errors in the order of the kinds above: ``{kind, class}`` with ``prediction`` and, for a wrong
        class, a poor fit or a duplicate, ``reference`` (positions in the image); a wrong class also has
        ``truth`` (the class of the reference box).
    """
    matched = {int(item["reference"]) for item in found["matches"]}
    free = [int(item["reference"]) for item in found["unmatched_references"]]
    errors: list[JsonObject] = []
    ranked = sorted(found["unmatched_predictions"], key=lambda item: -float(item["score"]))
    for item in ranked:
        position = int(item["prediction"])
        label = image.predictions[position].label
        iou = overlaps(image, position)
        same = [index for index in matched if image.references[index].label == label]
        twin = best_partner(iou, same, MATCH_IOU, 2.0)
        if twin is not None:
            errors.append({"kind": DUPLICATE, "class": label, "prediction": position, "reference": twin})
            continue
        other = best_partner(
            iou, [index for index in free if image.references[index].label != label], MATCH_IOU, 2.0
        )
        if other is not None:
            free.remove(other)
            truth = image.references[other].label
            errors.append(
                {
                    "kind": WRONG_CLASS,
                    "class": label,
                    "truth": truth,
                    "prediction": position,
                    "reference": other,
                }
            )
            continue
        loose = best_partner(
            iou, [index for index in free if image.references[index].label == label], FIT_IOU, MATCH_IOU
        )
        if loose is not None:
            free.remove(loose)
            errors.append({"kind": POOR_FIT, "class": label, "prediction": position, "reference": loose})
            continue
        if image.complete:
            errors.append({"kind": EXTRA, "class": label, "prediction": position})
    errors.extend(
        {"kind": MISSED, "class": image.references[index].label, "reference": index} for index in free
    )
    return sorted(errors, key=lambda error: KINDS.index(str(error["kind"])))


def kind_counts(errors: Sequence[JsonObject]) -> dict[str, int]:
    """Count the errors of an image by kind.

    Args:
        errors: the errors of the image.

    Returns:
        Every kind with its count (0 when absent).
    """
    counts = dict.fromkeys(KINDS, 0)
    for error in errors:
        counts[str(error["kind"])] += 1
    return counts


def sort_key(sort: str, counts: Mapping[str, int]) -> tuple[int, int]:
    """Give the key that puts the image with the most of what is asked first.

    Args:
        sort: ``worst`` (most errors, then most missed), ``missed`` or ``extra``.
        counts: the errors of the image by kind.

    Returns:
        A key to sort in ascending order.
    """
    total = sum(counts.values())
    if sort == MOST_MISSED:
        return (-counts[MISSED], -total)
    if sort == MOST_EXTRA:
        return (-counts[EXTRA], -total)
    return (-total, -counts[MISSED])


def errors_page(
    images: Sequence[ImageBoxes],
    levels: Mapping[str, Sequence[str]],
    threshold: float,
    classes: Collection[str] = (),
    kinds: Collection[str] = (),
    sort: str = WORST,
    offset: int = 0,
    limit: int = 50,
    matches: Sequence[ClassMatches] | None = None,
) -> JsonObject:
    """Give one page of the images with errors, with the counts of every kind.

    Args:
        images: the reference boxes and the predictions (with their scores) of the images of the evaluation.
        levels: image id to the level of each of its predictions, in order.
        threshold: the predictions with a lower score are not shown (looking only).
        classes: keep only the errors of these classes (all when empty; a wrong class counts for both).
        kinds: keep only these kinds (all when empty); the counts are taken before this filter.
        sort: ``worst``, ``missed`` or ``extra``.
        offset: the images skipped.
        limit: the most images given.
        matches: the matching of ``images`` when it was worked out already (the cache); None works it out.

    Returns:
        ``{total, counts_by_kind, images}``: ``total`` images with an error after the filters,
        ``counts_by_kind`` each kind with its ``boxes`` and ``images`` (class filter applied, not the kind
        filter), and the page: each image with ``image_id``, ``complete``, ``reference`` (``{class, bbox}``),
        ``model`` (``{class, bbox, level}``, the boxes that pass the threshold, in order), ``errors`` (the
        positions in ``model`` and ``reference``) and ``counts``. No score is given.
    """
    found = image_matches(images, match_dataset(images) if matches is None else matches, threshold)
    totals = {kind: {"boxes": 0, "images": 0} for kind in KINDS}
    rows: list[tuple[tuple[int, int], int, JsonObject]] = []
    for index, (image, entry) in enumerate(zip(images, found, strict=True)):
        errors = [
            error
            for error in classify_errors(image, entry)
            if not classes or error["class"] in classes or error.get("truth") in classes
        ]
        counts = kind_counts(errors)
        for kind, count in counts.items():
            totals[kind]["boxes"] += count
            totals[kind]["images"] += 1 if count else 0
        shown = [error for error in errors if not kinds or error["kind"] in kinds]
        if not shown:
            continue
        kept = [position for position, item in enumerate(image.predictions) if item.score >= threshold]
        place = {position: spot for spot, position in enumerate(kept)}
        own = list(levels.get(image.image_id, ()))
        row: JsonObject = {
            "image_id": image.image_id,
            "complete": image.complete,
            "reference": [{"class": item.label, "bbox": list(item.bbox)} for item in image.references],
            "model": [
                {
                    "class": image.predictions[position].label,
                    "bbox": list(image.predictions[position].bbox),
                    "level": own[position] if position < len(own) else None,
                }
                for position in kept
            ],
            "errors": [
                {**error, "prediction": place[int(error["prediction"])]} if "prediction" in error else error
                for error in shown
            ],
            "counts": kind_counts(shown),
        }
        rows.append((sort_key(sort, row["counts"]), index, row))
    rows.sort(key=lambda item: (item[0], item[1]))
    return {
        "total": len(rows),
        "counts_by_kind": totals,
        "images": [row for _, _, row in rows[offset : offset + limit]],
    }
