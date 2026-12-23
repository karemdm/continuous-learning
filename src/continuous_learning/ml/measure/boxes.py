"""Measure a detector on the reference boxes: mAP50 and mAP50-95 with a 95% interval (NumPy only).

It is the detection counterpart of ``ml/measure/measure.py`` and follows the same rules:

- The interval is a **group bootstrap**: the near-duplicate groups of the project (``data/groups.py``) are
  resampled with replacement (an image without a group is its own group), because copies of one picture are
  not independent evidence. The resampling is seeded, so the same predictions give the same interval. The
  point value is computed on the images themselves.
- The floor (``FLOOR_PER_CLASS``, 10 reference boxes per class) decides whether a number is shown: with fewer
  boxes in any class of the reference the measure says ``not_enough_data`` and gives no headline (a mean over
  classes with one class not measured is not mAP), but the classes at or above the floor keep their row with
  numbers and the ones below it keep only their counts. ``n`` (images and instances) goes with every number.
- Precision (and so the operating point of the precision-recall curve) is counted only on the images whose
  reference lists every object (``complete``): elsewhere an unmatched prediction may be a real object nobody
  drew. ``complete`` says on how many images it was counted; with none, precision is ``None``.
- ``small_sample`` is set when a class has fewer than ``SMALL_CLASS`` reference boxes or the reference fewer
  than ``SMALL_TOTAL``: the 101-point AP keeps the best precision it sees, so on few boxes it tends to read a
  little high. The value is not corrected; the screen says so.
- A large reference is capped to a **frozen, stratified evaluation subset** of at most ``SUBSET_CAP`` images
  (every measure passes that cap; None, no cap, is only for a caller that asks for it): the images are picked
  by a hash of their id, so the same images give the same subset whatever their order, and each class keeps
  its share of the images (a rare class keeps at least one image). A job that predicts only to measure
  chooses the subset first (``choose_subset``) and predicts its images alone; the measure then takes them as
  they are (``chosen_from``) instead of choosing again.

The AP follows the COCO rules (``ml/detection/box_matching.py``). The recall and the precision are given at
one score threshold and at IoU 0.5, overall (all boxes together) and per class, each with its interval.
``image_matches`` gives, for every image, the matches, the predictions without a reference box (false
positives) and the reference boxes without a prediction (misses), for the view that shows them.
"""

import hashlib
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from continuous_learning.core.storage import JsonObject
from continuous_learning.ml.detection.box_matching import (
    IGNORED,
    MAX_DETECTIONS,
    ApSummary,
    ClassMatches,
    ImageBoxes,
    interpolated_ap,
    iou_matrix,
    match_dataset,
    summarize,
)
from continuous_learning.ml.measure.measure import (
    CONFIDENCE,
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

SUBSET_CAP = 300
SMALL_CLASS = 30  # [Estimate] fewer reference boxes in a class than this is a small sample
SMALL_TOTAL = 100  # [Estimate] fewer reference boxes in all than this is a small sample
CURVE_POINTS = 101
DEFAULT_SCORE_THRESHOLD = 0.25
REFERENCE = "reference"
CHECK_SET = "check_set"
CROSS_VALIDATION = "cross_validation"
SOURCES = (REFERENCE, CHECK_SET, CROSS_VALIDATION)

__all__ = [
    "CONFIDENCE",
    "SUBSET_CAP",
    "BoxMeasure",
    "Grouped",
    "Referenced",
    "Subset",
    "choose_subset",
    "evaluation_subset",
    "measured_images",
    "precision_recall_curve",
    "image_matches",
    "measure_boxes",
]


class Labelled(Protocol):
    """Anything with a class."""

    @property
    def label(self) -> str:
        """Give the class.

        Returns:
            The class name.
        """


class Grouped(Protocol):
    """An image of an evaluation that may belong to a near-duplicate group."""

    @property
    def image_id(self) -> str:
        """Give the image id.

        Returns:
            The image id.
        """

    @property
    def group(self) -> str | None:
        """Give the near-duplicate group.

        Returns:
            The group, or None when the image is its own group.
        """


class Referenced(Protocol):
    """An image of an evaluation with its reference objects (boxes, masks...)."""

    @property
    def image_id(self) -> str:
        """Give the image id.

        Returns:
            The image id.
        """

    @property
    def references(self) -> Sequence[Labelled]:
        """Give the reference objects.

        Returns:
            The reference objects.
        """


@dataclass(frozen=True)
class BoxMeasure:
    """The measure of a detector and the data of the view of its errors.

    Attributes:
        summary: the numbers, for the model card (see ``measure_boxes``).
        images: for every image of the evaluation, in order, its matches and misses (see ``image_matches``).
    """

    summary: JsonObject
    images: list[JsonObject]


def stratum_of(image: Referenced, counts: Counter[str]) -> str:
    """Give the stratum of an image: its rarest class (the empty string for an image without boxes).

    Args:
        image: the image.
        counts: how many reference boxes each class has in the whole reference.

    Returns:
        The class with the fewest boxes among those of the image (alphabetical on a tie).
    """
    labels = {item.label for item in image.references}
    return min(labels, key=lambda label: (counts[label], label)) if labels else ""


def quotas(sizes: dict[str, int], cap: int) -> dict[str, int]:
    """Share ``cap`` images between the strata in proportion to their size, at least one each when possible.

    Args:
        sizes: how many images each stratum has.
        cap: the number of images to keep (smaller than the total).

    Returns:
        The number of images to keep from each stratum (the sum is ``cap``).
    """
    total = sum(sizes.values())
    ideal = {name: size * cap / total for name, size in sizes.items()}
    names = sorted(sizes, key=lambda name: (name == "", sizes[name], name))  # the rarest first, "" last
    if len(names) > cap:
        return {name: int(position < cap) for position, name in enumerate(names)}
    share = {name: max(1, int(ideal[name])) for name in names}
    while sum(share.values()) > cap:  # the "at least one" of small strata can overshoot
        biggest = max((name for name in names if share[name] > 1), key=lambda name: (share[name], name))
        share[biggest] -= 1
    while sum(share.values()) < cap:  # give the rest by the largest remainder
        room = [name for name in names if share[name] < sizes[name]]
        share[max(room, key=lambda name: (ideal[name] - share[name], name))] += 1
    return share


def evaluation_subset[Image: Referenced](
    images: Sequence[Image], cap: int | None = SUBSET_CAP, seed: int = SEED
) -> list[Image]:
    """Pick the frozen, stratified evaluation subset of a large reference.

    The subset depends only on the ids of the images (and on the seed), never on their order, so measuring
    the same reference again, or another model on it, uses the same images.

    Args:
        images: the reference images.
        cap: the most images to keep (None keeps all of them).
        seed: the seed of the pick.

    Returns:
        The images themselves when there are at most ``cap``; otherwise ``cap`` of them (each class keeps its
        share), in the order they were given.
    """
    if cap is None or len(images) <= cap:
        return list(images)
    counts = Counter(item.label for image in images for item in image.references)
    strata: dict[str, list[Image]] = {}
    for image in images:
        strata.setdefault(stratum_of(image, counts), []).append(image)
    share = quotas({name: len(items) for name, items in strata.items()}, cap)
    chosen: set[str] = set()
    for name, items in strata.items():
        ranked = sorted(
            items, key=lambda image: hashlib.sha256(f"{seed}:{image.image_id}".encode()).hexdigest()
        )
        chosen.update(image.image_id for image in ranked[: share[name]])
    return [image for image in images if image.image_id in chosen]


@dataclass(frozen=True)
class Subset:
    """The evaluation subset of a reference, chosen before its images are predicted.

    Attributes:
        ids: the images of the subset, in the order of the reference.
        total: how many reference images it was chosen from (the ``total`` of the ``subset`` of the measure).
        cap: the cap it was chosen with (the ``cap`` of the ``subset`` of the measure).
    """

    ids: list[str]
    total: int
    cap: int | None


def choose_subset(images: Sequence[Referenced], cap: int | None = SUBSET_CAP, seed: int = SEED) -> Subset:
    """Choose the evaluation subset of a reference before it is predicted, so only its images are predicted.

    It is the pick of ``evaluation_subset``, which reads only the ids and the classes of the reference: the
    same reference gives the same images, so a job that resumes after a restart asks for them again.

    Args:
        images: the reference images (their predictions, if any, are not read).
        cap: the most images to keep (None keeps all of them).
        seed: the seed of the pick.

    Returns:
        The ids of the chosen images, with how many images they were chosen from and the cap.
    """
    chosen = evaluation_subset(images, cap, seed)
    return Subset([image.image_id for image in chosen], len(images), cap)


def measured_images[Image: Referenced](
    images: Sequence[Image], cap: int | None, seed: int, chosen_from: int | None
) -> tuple[list[Image], JsonObject]:
    """Give the images a measure is made on and the ``subset`` it records.

    Args:
        images: the images of the evaluation, with their answers.
        cap: the most images evaluated.
        seed: the seed of the pick.
        chosen_from: None picks the subset of ``images`` here. Otherwise ``images`` are the subset
            ``choose_subset`` already chose among that many reference images (less the ones the model did
            not answer): they are all measured and the subset is not chosen again.

    Returns:
        The images measured, in the order given, and ``{total, used, cap}``.
    """
    if chosen_from is None:
        used = evaluation_subset(images, cap, seed)
        return used, {"total": len(images), "used": len(used), "cap": cap}
    return list(images), {"total": chosen_from, "used": len(images), "cap": cap}


def group_key(image: Grouped) -> str:
    """Give the group an image is resampled with.

    Args:
        image: the image (``group`` None makes it its own group).

    Returns:
        Its near-duplicate group, or a key of its own.
    """
    return image.group if image.group is not None else f"image:{image.image_id}"


def groups_in(images: Sequence[Grouped], present: np.ndarray) -> int:
    """Count the groups of some images: what a number counted on them is counted on.

    Args:
        images: the images.
        present: ``(images,)`` true for the images the number is counted on.

    Returns:
        How many groups hold at least one of them.
    """
    return len({group_key(image) for image, here in zip(images, present, strict=True) if here})


def bootstrap_weights(images: Sequence[Grouped], resamples: int, seed: int) -> tuple[np.ndarray, int]:
    """Draw how many times each image enters each resample, resampling whole groups.

    Args:
        images: the images (``group`` None makes an image its own group).
        resamples: how many resamples.
        seed: the seed.

    Returns:
        ``(resamples, images)`` counts and the number of groups.
    """
    keys = [group_key(image) for image in images]
    _, group_index = np.unique(np.asarray(keys), return_inverse=True)
    group_count = int(group_index.max()) + 1
    draws = np.random.default_rng(seed).multinomial(
        group_count, np.full(group_count, 1.0 / group_count), size=resamples
    )
    return draws[:, group_index].astype(np.int64), group_count


def counts_at(match: ClassMatches, score_threshold: float) -> tuple[np.ndarray, np.ndarray]:
    """Count, per image, the true and false positives at IoU 0.5 among the predictions that pass the score.

    Args:
        match: the matched predictions of a class.
        score_threshold: the predictions with a lower score are ignored.

    Returns:
        ``(images,)`` true positives and ``(images,)`` false positives.
    """
    kept = match.score >= score_threshold
    hit = match.matched[0] & kept
    miss = ~match.matched[0] & ~match.ignored[0] & kept
    size = len(match.references)
    return (
        np.bincount(match.image[hit], minlength=size).astype(np.float64),
        np.bincount(match.image[miss], minlength=size).astype(np.float64),
    )


def rates(
    true_positive: np.ndarray | float, false_positive: np.ndarray | float, reference: np.ndarray | float
) -> tuple[np.ndarray, np.ndarray]:
    """Compute recall and precision (NaN where there is nothing to divide by).

    Args:
        true_positive: true positives, any shape.
        false_positive: false positives, the same shape.
        reference: reference boxes, the same shape.

    Returns:
        The recall and the precision.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        recall = np.where(reference > 0, true_positive / reference, np.nan)
        precision = np.where(
            true_positive + false_positive > 0, true_positive / (true_positive + false_positive), np.nan
        )
    return recall, precision


def recall_precision(
    true_positive: np.ndarray,
    false_positive: np.ndarray,
    references: np.ndarray,
    complete: np.ndarray,
    weights: np.ndarray,
    images: Sequence[Grouped],
) -> tuple[JsonObject, JsonObject | None]:
    """Give recall (all images) and precision (complete images only), each with its interval.

    Args:
        true_positive: ``(images,)`` true positives at the threshold.
        false_positive: ``(images,)`` false positives at the threshold.
        references: ``(images,)`` reference boxes.
        complete: ``(images,)`` 1.0 for an image whose reference lists every object, else 0.0.
        weights: ``(resamples, images)`` the bootstrap draws.
        images: the images, for the groups a number is counted on when its draws never vary
            (``measure.steady_interval``).

    Returns:
        The recall and the precision as ``{value, low, high}``; the precision is None without a complete
        image.
    """
    recall, _ = rates(true_positive.sum(), false_positive.sum(), references.sum())
    recall_b, _ = rates(weights @ true_positive, weights @ false_positive, weights @ references)
    found = steady_estimate(recall_b, float(recall), groups_in(images, references > 0))
    if not complete.any():
        return found, None
    tp, fp = true_positive * complete, false_positive * complete
    _, precision = rates(tp.sum(), fp.sum(), references.sum())
    _, precision_b = rates(weights @ tp, weights @ fp, weights @ references)
    answered = groups_in(images, (tp + fp) > 0)
    return found, steady_estimate(precision_b, float(precision), answered)


def resampled_ap(match: ClassMatches, weights: np.ndarray) -> np.ndarray:
    """Compute the AP of a class on every resample.

    Args:
        match: the matched predictions of the class (best score first).
        weights: ``(resamples, images)`` how many times each image is drawn.

    Returns:
        ``(resamples, thresholds)`` AP (NaN when a resample has no reference box of the class). A prediction
        is repeated as many times as its image is drawn, in place, so the score order is kept.
    """
    matched, ignored = match.matched, match.ignored
    result = np.empty((len(weights), matched.shape[0]))
    for number_, draw in enumerate(weights):
        result[number_] = interpolated_ap(
            np.repeat(matched, draw[match.image], axis=1),
            int(draw @ match.references),
            np.repeat(ignored, draw[match.image], axis=1),
        )
    return result


def image_matches(
    images: Sequence[ImageBoxes],
    matches: Sequence[ClassMatches],
    score_threshold: float = DEFAULT_SCORE_THRESHOLD,
) -> list[JsonObject]:
    """Give, for every image, the matches and the errors at IoU 0.5 among the predictions that pass the score.

    Args:
        images: the images given to ``match_dataset``.
        matches: its result.
        score_threshold: the predictions with a lower score are not shown.

    Returns:
        One entry per image, in order: ``{image_id, matches, unmatched_predictions, unmatched_references}``.
        A match is ``{class, prediction, reference, score, iou}`` (positions in the predictions and in the
        reference boxes of the image), an unmatched prediction (a false positive) ``{class, prediction,
        score}`` and an unmatched reference box (a miss) ``{class, reference}``.
    """
    found: list[dict[str, list[JsonObject]]] = [
        {"matches": [], "unmatched_predictions": [], "unmatched_references": []} for _ in images
    ]
    taken: list[set[int]] = [set() for _ in images]
    for match in matches:
        for position in range(len(match.score)):
            if match.score[position] < score_threshold:
                continue
            index = int(match.image[position])
            prediction = int(match.prediction[position])
            partner = int(match.reference[0, position])
            if partner == IGNORED:
                continue  # on a left-out box: not a hit, not a false positive
            entry: JsonObject = {
                "class": match.label,
                "prediction": prediction,
                "score": round(float(match.score[position]), 6),
            }
            if partner < 0:
                found[index]["unmatched_predictions"].append(entry)
                continue
            box = np.array([images[index].predictions[prediction].bbox], dtype=np.float64)
            truth = np.array([images[index].references[partner].bbox], dtype=np.float64)
            taken[index].add(partner)
            found[index]["matches"].append(
                {**entry, "reference": partner, "iou": round(float(iou_matrix(box, truth)[0, 0]), 6)}
            )
    result: list[JsonObject] = []
    for index, image in enumerate(images):
        misses: list[JsonObject] = [
            {"class": item.label, "reference": position}
            for position, item in enumerate(image.references)
            if position not in taken[index] and not item.difficult
        ]
        result.append(
            {
                "image_id": image.image_id,
                "matches": sorted(found[index]["matches"], key=lambda item: int(str(item["prediction"]))),
                "unmatched_predictions": sorted(
                    found[index]["unmatched_predictions"], key=lambda item: int(str(item["prediction"]))
                ),
                "unmatched_references": misses,
            }
        )
    return result


def precision_recall_curve(
    matches: Sequence[ClassMatches], keep: np.ndarray, points: int = CURVE_POINTS
) -> JsonObject | None:
    """Give the precision-recall curve at IoU 0.5 of all the classes together, on some images.

    Args:
        matches: the matched predictions of every class.
        keep: ``(images,)`` True for the images the curve is counted on.
        points: how many recall points (evenly spaced from 0 to 1).

    Returns:
        ``{recall, precision}`` lists of ``points`` values (the precision is the envelope: the best precision
        at that recall or more, 0 past the last recall reached), or None when the images have no reference
        box.
    """
    references = sum(float(match.references[keep].sum()) for match in matches)
    if references == 0:
        return None
    scores = np.concatenate([match.score[keep[match.image]] for match in matches])
    hits = np.concatenate([match.matched[0][keep[match.image]] for match in matches])
    ignored = np.concatenate([match.ignored[0][keep[match.image]] for match in matches])
    order = np.argsort(-scores, kind="mergesort")
    true_positive = np.cumsum(hits[order])
    recall = true_positive / references
    precision = true_positive / np.maximum(np.cumsum(~ignored[order]), 1)
    envelope = np.maximum.accumulate(precision[::-1])[::-1] if len(order) else precision
    grid = np.arange(points) / (points - 1)  # not linspace: 0.35 must stay exactly 35/100
    spot = np.searchsorted(recall, grid, side="left")
    values = [float(envelope[index]) if index < len(envelope) else 0.0 for index in spot]
    return {"recall": [round(float(x), 4) for x in grid], "precision": [round(x, 4) for x in values]}


def measure_classes(
    rows: list[JsonObject],
    by_label: dict[str, ClassMatches],
    summary: ApSummary,
    weights: np.ndarray,
    used: Sequence[Grouped],
    mask: np.ndarray,
    score_threshold: float,
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
    """Fill the AP, recall and precision of each class at or above the floor, in place in ``rows``.

    Args:
        rows: one row per class of the reference (``class``, ``enough`` ...).
        by_label: the matches of each class, by label.
        summary: the point estimates of the whole evaluation (``summarize``).
        weights: the bootstrap weights of the images.
        used: the images evaluated.
        mask: 1 for a complete image, 0 otherwise.
        score_threshold: the score from which a prediction counts for recall and precision.

    Returns:
        The resampled APs of each measured class, and the true positives, false positives and reference
        boxes of each image, summed over the measured classes.
    """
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
    return class_aps, tp_all, fp_all, ref_all


def class_rows(sizes: Mapping[str, tuple[int, int]], classes: Sequence[str]) -> list[JsonObject]:
    """Give the row of each class of a measure, before its numbers are added.

    Args:
        sizes: by class of the reference, its images and boxes.
        classes: the classes the version learned; one with no reference box gets a row at 0.

    Returns:
        ``{class, images, instances, enough}`` per class of the reference, then per learned class it lacks.
    """
    rows: list[JsonObject] = [
        {"class": label, "images": size[0], "instances": size[1], "enough": size[1] >= FLOOR_PER_CLASS}
        for label, size in sizes.items()
    ]
    rows += [
        {"class": label, "images": 0, "instances": 0, "enough": False}
        for label in dict.fromkeys(classes)
        if label not in sizes
    ]
    return rows


def measure_boxes(
    images: Sequence[ImageBoxes],
    source: str = REFERENCE,
    score_threshold: float = DEFAULT_SCORE_THRESHOLD,
    cap: int | None = SUBSET_CAP,
    resamples: int = RESAMPLES,
    seed: int = SEED,
    max_detections: int = MAX_DETECTIONS,
    chosen_from: int | None = None,
    classes: Sequence[str] = (),
) -> BoxMeasure:
    """Measure the predictions of a detector against the reference boxes.

    Args:
        images: the reference boxes and the predictions of each image of the evaluation.
        source: where the reference comes from (``reference``, ``check_set`` or ``cross_validation``).
        score_threshold: the score from which a prediction counts for recall and precision.
        cap: the most images evaluated (``SUBSET_CAP``, the cap of every measure; None for no cap).
        resamples: bootstrap resamples.
        seed: the seed of the subset and of the resampling.
        max_detections: the most predictions kept per image and class.
        chosen_from: None picks the subset here; otherwise ``images`` are a subset ``choose_subset`` chose
            among that many reference images before they were predicted (see ``measured_images``).
        classes: the classes the version learned: one with no reference box gets a row with 0 boxes, so the
            headline is withheld as for a class under the floor.

    Returns:
        A ``BoxMeasure``. Its ``summary`` is ``{source, status, n, floor, classes, ...}``: ``n`` is
        ``{images, instances}`` of the images evaluated (the left-out reference boxes not counted),
        ``left_out`` is how many reference boxes were left out as difficult (0 unless the caller marked them),
        ``status`` is ``none`` without any reference box,
        ``not_enough_data`` when a class has fewer than ``FLOOR_PER_CLASS`` reference boxes (only the counts
        are then given) and ``measured`` otherwise, with ``map50`` and ``map50_95`` (each ``{value, low,
        high}``), ``recall`` and ``precision`` (the same, at ``score_threshold`` and IoU 0.5, all boxes
        together; precision only on the complete images, None without any) and ``curve`` (the
        precision-recall curve on the complete images, or None); always ``subset`` (``{total, used, cap}``),
        ``complete`` (``{images, of}``), ``small_sample``, ``groups``, ``resamples`` and ``seed`` once there
        is a reference box. ``classes`` lists every class of the reference with ``images``, ``instances``,
        ``enough`` (with each learned class that has none, at 0) and, for a class at or above the floor
        (even when the headline is withheld), its ``ap50``, ``ap50_95``, ``recall`` and ``precision`` with
        interval. The ``images`` of the result have the matches of each image.

    Raises:
        ValueError: if ``source`` is not one of ``SOURCES``.
    """
    if source not in SOURCES:
        raise ValueError(f"unknown source {source!r}")
    used, subset = measured_images(images, cap, seed, chosen_from)
    matches = match_dataset(used, max_detections=max_detections)
    summary = summarize(matches)
    sizes = {row.label: (row.images, row.instances) for row in summary.classes}
    rows = class_rows(sizes, classes)
    total = sum(size[1] for size in sizes.values())
    result: JsonObject = {
        "source": source,
        "primary": MAP50,
        "n": {"images": len(used), "instances": total},
        "left_out": sum(item.difficult for image in used for item in image.references),
        "floor": FLOOR_PER_CLASS,
        "status": NO_REFERENCE if not total else MEASURED,
        "subset": subset,
        "classes": rows,
    }
    if not total:
        return BoxMeasure(result, [])
    weights, group_count = bootstrap_weights(used, resamples, seed)
    complete = np.array([image.complete for image in used], dtype=bool)
    result.update(
        score_threshold=number(score_threshold),
        iou=0.5,
        groups=group_count,
        resamples=resamples,
        seed=seed,
        complete={"images": int(complete.sum()), "of": len(used)},
        small_sample=total < SMALL_TOTAL or any(int(row["instances"]) < SMALL_CLASS for row in rows),
    )
    by_label = {match.label: match for match in matches}
    mask = complete.astype(np.float64)
    class_aps, tp_all, fp_all, ref_all = measure_classes(
        rows, by_label, summary, weights, used, mask, score_threshold
    )
    if any(not row["enough"] for row in rows):
        result["status"] = NOT_ENOUGH_DATA
        return BoxMeasure(result, image_matches(used, matches, score_threshold))
    stacked = np.stack(class_aps, axis=1)
    map50_b = np.nanmean(stacked[:, :, 0], axis=1)
    map5095_b = np.nanmean(stacked.mean(axis=2), axis=1)
    units = groups_in(used, ref_all > 0)
    result["map50"] = steady_estimate(map50_b, summary.map50, units)
    result["map50_95"] = steady_estimate(map5095_b, summary.map50_95, units)
    result["recall"], result["precision"] = recall_precision(tp_all, fp_all, ref_all, mask, weights, used)
    result["curve"] = precision_recall_curve(matches, complete) if complete.any() else None
    return BoxMeasure(result, image_matches(used, matches, score_threshold))
