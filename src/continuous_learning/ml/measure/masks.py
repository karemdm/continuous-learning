"""Measure an instance segmentation model on the reference masks: mask mAP50 and mAP50-95 with intervals.

It is the instance segmentation counterpart of ``ml/measure/boxes.py`` and keeps its rules; only the
IoU is the one of the pixels (``ml/segmentation/mask_matching.py``):

- The primary figure is **mask mAP50**: the mean over classes of the AP at mask IoU 0.5 (COCO rules: 101
  recall points, the precision envelope, a reference mask matched once). Recall and precision are given at
  one score threshold, all masks together and per class, each with its interval; precision counts only the
  images whose reference lists every object (``complete``). **Mask mAP50-95** (the AP averaged over the IoU
  thresholds 0.50 to 0.95, as COCO) is given next to it, for information.
- The interval is a seeded **group bootstrap** of the near-duplicate groups (``ml/core/groups.py``): the same
  predictions give the same interval. ``n`` (images and instances) goes with every number; the reference masks
  flagged difficult are left out of it when the caller marked them (``left_out`` says how many).
- The floor is ``FLOOR_PER_CLASS`` reference masks per class: with fewer in any class the measure says
  ``not_enough_data`` and gives no mAP; the classes at or above it keep their numbers.
- A large reference is capped to the frozen, stratified evaluation subset of ``measure_boxes``
  (``SUBSET_CAP`` images, picked by a hash of the id), or measured on the subset a job chose before it
  predicted (``chosen_from``). The images are **streamed**: the index (ids, classes, group) is all that is
  held, and the masks of one image are read by ``load`` when its turn comes.
- For the view of the worst images each image gets the mean over its reference masks of the best IoU with a
  prediction of the class that passes the score threshold (``iou``; 0 for a missed object), its matches at IoU
  0.5, its false positives and its misses; ``images`` lists the images from the worst.
"""

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass

import numpy as np

from continuous_learning.core.storage import JsonObject
from continuous_learning.ml.detection.box_matching import MAX_DETECTIONS, UNMATCHED, summarize
from continuous_learning.ml.measure.boxes import (
    CHECK_SET,
    CROSS_VALIDATION,
    DEFAULT_SCORE_THRESHOLD,
    REFERENCE,
    SMALL_CLASS,
    SMALL_TOTAL,
    SOURCES,
    SUBSET_CAP,
    bootstrap_weights,
    counts_at,
    groups_in,
    measured_images,
    precision_recall_curve,
    recall_precision,
    resampled_ap,
)
from continuous_learning.ml.measure.measure import (
    FLOOR_PER_CLASS,
    MEASURED,
    NO_REFERENCE,
    NOT_ENOUGH_DATA,
    RESAMPLES,
    SEED,
    number,
    steady_estimate,
)
from continuous_learning.ml.measure.primary import MAP50
from continuous_learning.ml.segmentation.mask_matching import ImageMasks, MaskMatches, match_masks

__all__ = [
    "CHECK_SET",
    "CROSS_VALIDATION",
    "REFERENCE",
    "MaskIndex",
    "MaskLabel",
    "MaskMeasure",
    "measure_instance_masks",
]


@dataclass(frozen=True)
class MaskLabel:
    """The class of a reference mask, without its pixels.

    Attributes:
        label: the class.
        difficult: the mask is flagged difficult and the measure leaves it out (the Evaluate option).
    """

    label: str
    difficult: bool = False


@dataclass(frozen=True)
class MaskIndex:
    """What is known of an image before its masks are read: enough to pick the subset and the groups.

    Attributes:
        image_id: the image id.
        references: the class of each reference mask.
        group: the near-duplicate group (the image is its own group when None).
        complete: the reference lists every object of the image.
    """

    image_id: str
    references: Sequence[MaskLabel]
    group: str | None = None
    complete: bool = True


@dataclass(frozen=True)
class MaskMeasure:
    """The measure of an instance segmentation model and the data of the view of its worst images.

    Attributes:
        summary: the numbers, for the model card (see ``measure_instance_masks``).
        images: for every image of the evaluation, worst first, its IoU, matches and misses.
        matches: the matched predictions of every class, with which images were read (what a comparison of two
            versions needs); None when there was no reference mask.
    """

    summary: JsonObject
    images: list[JsonObject]
    matches: MaskMatches | None = None


def image_views(found: MaskMatches, score_threshold: float) -> list[JsonObject]:
    """Give, for every image, its IoU, matches and errors at IoU 0.5 among the predictions that pass.

    Args:
        found: the matches of the images.
        score_threshold: the predictions with a lower score are not shown.

    Returns:
        One entry per image, the worst first (images without a reference mask last): ``{image_id, iou,
        matches, unmatched_predictions, unmatched_references}``. A match is ``{class, prediction, reference,
        score, iou}``, a false positive ``{class, prediction, score}`` and a miss ``{class, reference}``.
    """
    views: list[JsonObject] = []
    for position, image_id in enumerate(found.image_ids):
        matches: list[JsonObject] = []
        extra: list[JsonObject] = []
        for label, prediction, reference, value in found.pairs[position]:
            score = found.scores[position][prediction]
            if score < score_threshold:
                continue
            entry: JsonObject = {"class": label, "prediction": prediction, "score": round(float(score), 6)}
            if reference == UNMATCHED:
                extra.append(entry)
            else:
                matches.append({**entry, "reference": reference, "iou": round(value, 6)})
        best = found.best[position]
        views.append(
            {
                "image_id": image_id,
                "iou": number(float(np.mean(best))) if best else None,
                "matches": matches,
                "unmatched_predictions": extra,
                "unmatched_references": [
                    {"class": label, "reference": reference} for label, reference in found.misses[position]
                ],
            }
        )
    return sorted(views, key=lambda item: (item["iou"] is None, item["iou"] or 0.0, str(item["image_id"])))


def stream(used: Sequence[MaskIndex], load: Callable[[str], ImageMasks]) -> Iterator[ImageMasks]:
    """Read the masks of the images one at a time.

    Args:
        used: the images of the evaluation.
        load: gives the masks of an image from its id.

    Yields:
        The images in order, each one only when asked for.
    """
    for item in used:
        image = load(item.image_id)
        yield ImageMasks(item.image_id, image.references, image.predictions, item.group, item.complete)


def measure_instance_masks(
    index: Sequence[MaskIndex],
    load: Callable[[str], ImageMasks],
    source: str = REFERENCE,
    score_threshold: float = DEFAULT_SCORE_THRESHOLD,
    cap: int | None = SUBSET_CAP,
    resamples: int = RESAMPLES,
    seed: int = SEED,
    max_detections: int = MAX_DETECTIONS,
    chosen_from: int | None = None,
) -> MaskMeasure:
    """Measure the predictions of an instance segmentation model against the reference masks.

    Args:
        index: the images of the reference with the class of each mask, their group and whether they are
            complete.
        load: gives the reference masks and the predictions of an image from its id (called once per image of
            the evaluation, in order; only that image is in memory).
        source: where the reference comes from (``reference``, ``check_set`` or ``cross_validation``).
        score_threshold: the score from which a prediction counts for recall, precision and the views.
        cap: the most images evaluated (``SUBSET_CAP``, the cap of every measure; None for no cap).
        resamples: bootstrap resamples.
        seed: the seed of the subset and of the resampling.
        max_detections: the most predictions kept per image and class.
        chosen_from: None picks the subset here; otherwise ``index`` is a subset ``choose_subset`` chose among
            that many reference images before they were predicted (see ``measured_images``).

    Returns:
        A ``MaskMeasure``. Its ``summary`` is ``{source, status, n, floor, classes, subset, ...}`` as in
        ``measure_boxes``: ``status`` is ``none`` without any reference mask,
        ``not_enough_data`` when a class has fewer than ``FLOOR_PER_CLASS`` reference masks and ``measured``
        otherwise, with ``map50``, ``map50_95`` (informative), ``recall``, ``precision`` and ``curve`` (the
        last three and ``iou`` at mask IoU 0.5); each class that is at or above the floor has its ``ap50``,
        ``ap50_95``, ``recall`` and ``precision`` with interval. ``images`` is ``image_views``.

    Raises:
        ValueError: if ``source`` is not one of ``SOURCES``.
    """
    if source not in SOURCES:
        raise ValueError(f"unknown source {source!r}")
    used, subset = measured_images(index, cap, seed, chosen_from)
    found = match_masks(stream(used, load), max_detections, score_threshold=score_threshold)
    summary = summarize(found.classes)
    sizes = {row.label: (row.images, row.instances) for row in summary.classes}
    rows: list[JsonObject] = [
        {"class": label, "images": size[0], "instances": size[1], "enough": size[1] >= FLOOR_PER_CLASS}
        for label, size in sizes.items()
    ]
    total = sum(size[1] for size in sizes.values())
    result: JsonObject = {
        "source": source,
        "primary": MAP50,
        "n": {"images": len(used), "instances": total},
        "left_out": sum(found.left_out),
        "floor": FLOOR_PER_CLASS,
        "status": NO_REFERENCE if not total else MEASURED,
        "subset": subset,
        "classes": rows,
    }
    if not total:
        return MaskMeasure(result, [])
    weights, group_count = bootstrap_weights(used, resamples, seed)
    complete = np.array(found.complete, dtype=bool)
    result.update(
        score_threshold=number(score_threshold),
        iou=0.5,
        groups=group_count,
        resamples=resamples,
        seed=seed,
        complete={"images": int(complete.sum()), "of": len(used)},
        small_sample=total < SMALL_TOTAL or any(int(row["instances"]) < SMALL_CLASS for row in rows),
    )
    by_label = {match.label: match for match in found.classes}
    mask = complete.astype(np.float64)
    class_aps: list[np.ndarray] = []
    tp_all = np.zeros(len(used))
    fp_all = np.zeros(len(used))
    ref_all = np.zeros(len(used))
    for position, row in enumerate(rows):
        if not row["enough"]:
            continue
        match = by_label[str(row["class"])]
        class_ap = resampled_ap(match, weights)
        class_aps.append(class_ap)
        tp, fp = counts_at(match, score_threshold)
        tp_all, fp_all, ref_all = tp_all + tp, fp_all + fp, ref_all + match.references
        units = groups_in(used, match.references > 0)
        row["ap50"] = steady_estimate(class_ap[:, 0], summary.classes[position].ap50, units)
        row["ap50_95"] = steady_estimate(class_ap.mean(axis=1), summary.classes[position].ap50_95, units)
        row["recall"], row["precision"] = recall_precision(tp, fp, match.references, mask, weights, used)
    views = image_views(found, score_threshold)
    if any(not row["enough"] for row in rows):
        result["status"] = NOT_ENOUGH_DATA
        return MaskMeasure(result, views, found)
    stacked = np.stack(class_aps, axis=1)
    units = groups_in(used, ref_all > 0)
    result["map50"] = steady_estimate(np.nanmean(stacked[:, :, 0], axis=1), summary.map50, units)
    result["map50_95"] = steady_estimate(np.nanmean(stacked.mean(axis=2), axis=1), summary.map50_95, units)
    result["recall"], result["precision"] = recall_precision(tp_all, fp_all, ref_all, mask, weights, used)
    result["curve"] = precision_recall_curve(found.classes, complete) if complete.any() else None
    return MaskMeasure(result, views, found)
