"""Measure a version by group: of images (a tag, an import batch) or of objects (their size) (NumPy only).

An average over the images kept to measure hides where a model fails: on one supplier, at night, on small
defects. This module splits the measure of one version into groups and gives, for each, the metric of the
type with its interval, by the code of the whole measure and with its floor:

- **classification**: the macro-F1 of ``measure.measure`` on the images of the group, so its floor
  (``FLOOR_PER_CLASS`` images of every class the group shows) holds per group;
- **boxes and separate objects (masks)**: the mAP50 (IoU 0.5) over the classes of the group, from the matches
  of the whole measure (``ClassMatches``), with the group bootstrap of ``ml/measure/boxes.py`` and its floor
  (``FLOOR_PER_CLASS`` reference objects of every class the group shows).

Below the floor a group says ``not_enough_data`` and gives no number; ``n`` always goes with it. When the
whole measure (every image, or object, the groups split) is below its floor, no group gives a number either
(``reason`` ``whole``): a group number would read as a measure the screen says there is not.

**One class.** A classification group whose images are all of one class (an import folder per class) has no
macro-F1 worth reading: it gives the recall of that class (``value_of`` ``recall``), and it is compared with
the recall of the same class on the rest. When every group is one class and every class one group, the
split repeats the measure per class (``same_as_classes``).

**Much worse.** A group is ``much_worse`` when its interval lies wholly below the interval of the rest
(the measured images, or objects, that are not in the group): the two do not overlap. With no number for the
group or for the rest, it is never set.

**Show the errors.** A much worse group also gives the ids of its images with an error (``errors``, and
``error_ids`` up to ``ERRORS_SHOWN``, the most the Data filter of ids takes): for classification a wrong
answer; for objects, at the saved score threshold, a reference object of the group no prediction found or a
prediction of the group that found none.

**Object size.** An object is ``small``, ``medium`` or ``large`` by the share of the image its area covers:
below ``SMALL_BELOW``, from ``LARGE_FROM``, medium between. The cut-offs are the COCO ones (32 and 96 pixels
squared) as shares of a 640 x 480 image [Estimate]. The predictions are matched once on all objects; a group
of one size then keeps the reference objects of that size, the predictions matched to them and the unmatched
predictions of that size; a prediction matched to an object of another size is left out of both, as COCO
ignores it. An unmatched prediction whose area is not known (``UNKNOWN``) is in no size group.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from continuous_learning.core.storage import JsonObject
from continuous_learning.ml.detection.box_matching import ClassMatches, summarize
from continuous_learning.ml.measure.boxes import Grouped, bootstrap_weights, groups_in, resampled_ap
from continuous_learning.ml.measure.measure import (
    FLOOR_PER_CLASS,
    MEASURED,
    NO_REFERENCE,
    NOT_ENOUGH_DATA,
    RESAMPLES,
    SEED,
    measure,
    steady_estimate,
)

TAG = "tag"
BATCH = "batch"
SIZE = "size"
SIZES = ("small", "medium", "large")
SMALL_BELOW = 0.0033  # [Estimate] COCO small (32 x 32 pixels) as a share of a 640 x 480 image
LARGE_FROM = 0.03  # [Estimate] COCO large (96 x 96 pixels) as a share of a 640 x 480 image
UNKNOWN = len(SIZES)  # the size column of an object whose area was not read
EVERY_SIZE = (*range(len(SIZES)), UNKNOWN)
ERRORS_SHOWN = 500  # the most ids the Data filter of ids takes (``components/ids-chip.js``)
UNUSED = "uncertain"  # the level given to ``measure`` (the levels do not change the macro-F1)
WHOLE = "whole"  # the reason of a group without a number because the whole measure is below its floor
RECALL = "recall"


@dataclass(frozen=True)
class Measured:
    """The measure of one group.

    Attributes:
        n: the images (classification) or the reference objects (boxes, masks) it is counted on.
        images: the images it is counted on.
        status: ``measured``, ``not_enough_data`` (below the floor) or ``none`` (nothing to measure).
        value: the metric ``{value, low, high}`` when measured, else None.
        single: the class of a classification group of one class (``value`` is then its recall), else None.
        recall: the recall ``{value, low, high}`` of each class, for a classification measure.
        one_side: True when an anomaly group of Normal images only has no AUROC (no defect image to rank).
        vs_normal: True when an anomaly group of defect images only was ranked against every Normal image
            kept to measure.
    """

    n: int
    images: int
    status: str
    value: JsonObject | None = None
    single: str | None = None
    recall: dict[str, JsonObject] | None = None
    one_side: bool = False
    vs_normal: bool = False


@dataclass(frozen=True)
class Answered:
    """An image kept to measure with the class of its reference and the class a version answered.

    Attributes:
        image_id: the image.
        truth: the reference class.
        answer: the class the version gave.
        group: its near-duplicate group (None: its own group).
    """

    image_id: str
    truth: str
    answer: str
    group: str | None = None


@dataclass(frozen=True)
class MeasuredImage:
    """An image of a measure of objects, for the bootstrap.

    Attributes:
        image_id: the image.
        group: its near-duplicate group (None: its own group).
    """

    image_id: str
    group: str | None = None


@dataclass(frozen=True)
class SizedMatches:
    """The matched predictions of one class at IoU 0.5 with the size of every object.

    Attributes:
        match: the predictions of the class over the measured images (best score first).
        prediction_size: ``(N,)`` the size of each prediction: of its matched reference object, else its own
            (``UNKNOWN`` when not read).
        reference_sizes: ``(I, len(SIZES) + 1)`` the reference objects of the class in each image by size,
            ``UNKNOWN`` in the last column.
    """

    match: ClassMatches
    prediction_size: np.ndarray
    reference_sizes: np.ndarray


@dataclass(frozen=True)
class ObjectPart:
    """A group of a measure of objects: some images and some sizes.

    Attributes:
        images: ``(I,)`` true for the measured images in the group.
        sizes: the size columns kept (``EVERY_SIZE`` for a group of images).
    """

    images: np.ndarray
    sizes: tuple[int, ...] = EVERY_SIZE


def size_of(share: float | None) -> int:
    """Give the size of an object from the share of the image its area covers.

    Args:
        share: the area of the object divided by the area of the image; None when not known.

    Returns:
        The position in ``SIZES``, or ``UNKNOWN``.
    """
    if share is None:
        return UNKNOWN
    if share < SMALL_BELOW:
        return 0
    return 2 if share >= LARGE_FROM else 1


def much_worse(group: Measured, rest: Measured) -> bool:
    """Tell whether a group is clearly worse than the rest: its interval lies below the other one.

    Args:
        group: the measure of the group.
        rest: the measure of the rest.

    Returns:
        True when both have a number and the upper bound of the group is below the lower bound of the rest
        (for a group of one class, of the recall of that class on the rest).
    """
    other = rest.value if group.single is None else (rest.recall or {}).get(group.single)
    if group.value is None or other is None:
        return False
    high, low = group.value.get("high"), other.get("low")
    return high is not None and low is not None and float(high) < float(low)


def sides_of(found: Measured) -> JsonObject:
    """Give the marks of an anomaly group that holds images of one side only.

    Args:
        found: the measure of the group.

    Returns:
        ``{"one_side": True}`` for Normal images only, ``{"vs_normal": True}`` for defect images only, else
        nothing.
    """
    marks: JsonObject = {}
    if found.one_side:
        marks["one_side"] = True
    if found.vs_normal:
        marks["vs_normal"] = True
    return marks


def group_rows[Part](
    parts: Sequence[tuple[str | None, Part, Part]],
    score: Callable[[Part], Measured],
    metric: str,
    wrong: Callable[[Part], list[str]] | None = None,
    whole: Part | None = None,
    withheld: bool = False,
) -> list[JsonObject]:
    """Measure every group and the rest of it.

    Args:
        parts: ``(key, group, rest)`` of each group, in the order they are shown.
        score: measures a group.
        metric: the name of the metric in a row (``macro_f1``, ``map50``, ``mask_map50``, ``auroc``).
        wrong: gives the ids of the images of a group with an error (None: no ids).
        whole: everything the groups split; below its floor no group gives a number (None: not checked).
        withheld: True when the measure of the version has no headline: no group gives a number either.

    Returns:
        One row per group: ``{group, n, images, status, much_worse}`` (``one_side`` when a group of
        the anomaly type holds Normal images only, ``vs_normal`` when it holds defect images only) and the
        metric ``{value, low, high}`` when measured (``value_of`` ``recall`` for a group of one class). The
        rest is measured only for a group with a number; a much worse group adds ``rest`` (the metric of the
        rest) and, with ``wrong``, ``errors`` and ``error_ids`` (``ERRORS_SHOWN`` at most). Below the floor of
        ``whole`` every row says ``not_enough_data`` with ``reason`` ``whole``, as when the headline is
        withheld.
    """
    blocked = withheld or (whole is not None and score(whole).value is None)
    rows: list[JsonObject] = []
    for key, part, rest in parts:
        found = score(part)
        row: JsonObject = {
            "group": key,
            "n": found.n,
            "images": found.images,
            "status": found.status,
            "much_worse": False,
            **sides_of(found),
        }
        if blocked:
            row.update(status=NOT_ENOUGH_DATA, reason=WHOLE)
        elif found.value is not None:
            row[metric] = found.value
            if found.single is not None:
                row["value_of"] = RECALL
            other = score(rest)
            row["much_worse"] = much_worse(found, other)
            if row["much_worse"]:
                row["rest"] = other.value if found.single is None else (other.recall or {})[found.single]
            if row["much_worse"] and wrong is not None:
                ids = wrong(part)
                row["errors"] = len(ids)
                row["error_ids"] = ids[:ERRORS_SHOWN]
        rows.append(row)
    return rows


def compare_rows[Part](
    parts: Sequence[tuple[str | None, Part, Part]],
    first: Callable[[Part], Measured],
    second: Callable[[Part], Measured],
    paired: Callable[[Part], JsonObject],
    whole: Part | None = None,
) -> list[JsonObject]:
    """Measure two versions on every group of the images both answered.

    Args:
        parts: ``(key, group, rest)`` of each group, in the order they are shown (the rest is not used).
        first: measures a group with version A.
        second: measures a group with version B.
        paired: gives the paired difference B - A on a group, ``{difference, change}`` (and, for
            classification, ``blocked`` and ``discordant``), when both versions have a number.
        whole: everything the groups split; below its floor no group gives a number (None: not checked).

    Returns:
        One row per group: ``{group, n, images, status, change}`` (with ``one_side`` or ``vs_normal`` as in
        ``group_rows``) and, when both have a number, ``a`` and
        ``b`` (``{value, low, high}`` of the metric, ``value_of`` ``recall`` for a group of one class), kept
        for reading, with what ``paired`` gives: the ``change`` comes from the interval of the difference,
        never from the two intervals; else ``change`` is None. The status is the one of a side without a
        number (both sides count the same images and references). Below the floor of ``whole`` every row says
        ``not_enough_data`` with ``reason`` ``whole``, as when the headline is withheld.
    """
    blocked = whole is not None and first(whole).value is None
    rows: list[JsonObject] = []
    for key, part, _ in parts:
        if blocked:
            one = first(part)
            shown = {"group": key, "n": one.n, "images": one.images, "status": NOT_ENOUGH_DATA}
            rows.append({**shown, "change": None, "reason": WHOLE})
            continue
        one, two = first(part), second(part)
        status = one.status if one.value is None or two.value is not None else two.status
        row: JsonObject = {
            "group": key,
            "n": one.n,
            "images": one.images,
            "status": status,
            "change": None,
            **sides_of(one),
        }
        if one.value is not None and two.value is not None:
            row.update(a=one.value, b=two.value, **paired(part))
            if one.single is not None:
                row["value_of"] = RECALL
        rows.append(row)
    return rows


def class_wrong(images: Sequence[Answered], chosen: Sequence[int]) -> list[str]:
    """Give the images of a group a classifier answered wrong.

    Args:
        images: the measured images.
        chosen: the positions of the images of the group.

    Returns:
        Their ids, sorted.
    """
    return sorted(images[p].image_id for p in chosen if images[p].truth != images[p].answer)


def object_wrong(
    classes: Sequence[SizedMatches], used: Sequence[str], threshold: float, part: ObjectPart
) -> list[str]:
    """Give the images of a group of objects with an error at the saved score threshold.

    Args:
        classes: the matches of every class on the measured images, with the sizes.
        used: the ids of the measured images, in the order of the matches.
        threshold: the saved score threshold: a weaker prediction does not count.
        part: the group.

    Returns:
        The ids, sorted, of the images of the group where a reference object of its sizes was not found by a
        prediction at the threshold, or a prediction of its sizes at the threshold found none.
    """
    bad = np.zeros(len(used), dtype=bool)
    for sized in classes:
        match = sized.match
        kept = (match.score >= threshold) & np.isin(sized.prediction_size, list(part.sizes))
        kept &= part.images[match.image]
        found = match.reference[0] >= 0
        kept &= ~match.ignored[0]  # on a left-out box: neither found nor wrong
        bad[match.image[kept & ~found]] = True
        hits = np.bincount(match.image[kept & found], minlength=len(used))
        wanted = sized.reference_sizes[:, list(part.sizes)].sum(axis=1)
        bad |= part.images & (wanted > hits)
    return sorted(used[int(position)] for position in np.flatnonzero(bad))


def class_measured(
    images: Sequence[Answered], chosen: Sequence[int], resamples: int = RESAMPLES, seed: int = SEED
) -> Measured:
    """Measure the answers of a classifier on some images, as the whole measure does.

    Args:
        images: the measured images.
        chosen: the positions of the images of the group.
        resamples: bootstrap resamples.
        seed: the seed of the resampling.

    Returns:
        The macro-F1 with its interval (``measure.measure``), or the recall of the class for a group of one
        class, and the recall of every class; ``not_enough_data`` when a class of the group has fewer than
        ``FLOOR_PER_CLASS`` images.
    """
    picked = [images[position] for position in chosen]
    found = measure(
        [image.truth for image in picked],
        [image.answer for image in picked],
        [UNUSED] * len(picked),
        [image.group or image.image_id for image in picked],
        resamples,
        seed,
    )
    status = str(found["status"])
    if status != MEASURED:
        return Measured(len(picked), len(picked), status)
    recall = {str(row["class"]): row["recall"] for row in found["classes"] if "recall" in row}
    truths = {image.truth for image in picked}
    single = next(iter(truths)) if len(truths) == 1 else None
    value = recall.get(single) if single is not None else found.get("macro_f1")
    return Measured(len(picked), len(picked), status, value, single, recall)


def selected(sized: SizedMatches, part: ObjectPart) -> ClassMatches:
    """Keep the predictions and the reference objects of a class that belong to a group.

    Args:
        sized: the class.
        part: the group.

    Returns:
        The matches of the class on the images of the group only (positions renumbered), with the reference
        objects and the predictions of its sizes.
    """
    match, columns = sized.match, list(part.sizes)
    keep = part.images[match.image] & np.isin(sized.prediction_size, columns)
    renumbered = np.cumsum(part.images) - 1
    return ClassMatches(
        match.label,
        renumbered[match.image[keep]],
        match.prediction[keep],
        match.score[keep],
        match.reference[:1, keep],
        sized.reference_sizes[:, columns].sum(axis=1)[part.images].astype(np.int64),
    )


def map50(
    matches: Sequence[ClassMatches], images: Sequence[Grouped], resamples: int = RESAMPLES, seed: int = SEED
) -> Measured:
    """Give the mAP50 of some matches with its group-bootstrap interval, as the whole measure does.

    Args:
        matches: the matches of every class on the images (positions into ``images``).
        images: the images, for the near-duplicate groups.
        resamples: bootstrap resamples.
        seed: the seed of the resampling.

    Returns:
        ``n`` reference objects; ``none`` without any, ``not_enough_data`` when a class shown has fewer than
        ``FLOOR_PER_CLASS``, else the mAP50 with its interval (the Wilson one when the draws never vary).
    """
    shown = [match for match in matches if int(match.references.sum()) > 0]
    total = sum(int(match.references.sum()) for match in shown)
    if not total:
        return Measured(0, len(images), NO_REFERENCE)
    if any(int(match.references.sum()) < FLOOR_PER_CLASS for match in shown):
        return Measured(total, len(images), NOT_ENOUGH_DATA)
    weights, _ = bootstrap_weights(images, resamples, seed)
    drawn = np.stack([resampled_ap(match, weights)[:, 0] for match in shown], axis=1)
    present = np.sum([match.references for match in shown], axis=0) > 0
    value = steady_estimate(np.nanmean(drawn, axis=1), summarize(shown).map50, groups_in(images, present))
    return Measured(total, len(images), MEASURED, value)


def objects_measured(
    classes: Sequence[SizedMatches],
    images: Sequence[Grouped],
    part: ObjectPart,
    resamples: int = RESAMPLES,
    seed: int = SEED,
) -> Measured:
    """Measure the objects of a group.

    Args:
        classes: the matches of every class on the measured images, with the sizes.
        images: the measured images.
        part: the group.
        resamples: bootstrap resamples.
        seed: the seed of the resampling.

    Returns:
        The mAP50 of the group (``map50``).
    """
    inside = [image for image, here in zip(images, part.images, strict=True) if here]
    return map50([selected(sized, part) for sized in classes], inside, resamples, seed)


def image_parts(
    keys: Sequence[Sequence[str]], untagged: bool
) -> list[tuple[str | None, list[int], list[int]]]:
    """Split the measured images into groups by their keys (tags, or one import batch each).

    Args:
        keys: the keys of each measured image (an image with several tags is in several groups).
        untagged: add a group (key None) for the images without any key, after the others.

    Returns:
        ``(key, positions, rest)`` per group, by key without regard to case; ``rest`` is every other image.
    """
    found: dict[str, list[int]] = {}
    for position, names in enumerate(keys):
        for name in names:
            found.setdefault(name, []).append(position)
    every = range(len(keys))
    parts: list[tuple[str | None, list[int], list[int]]] = []
    for name in sorted(found, key=lambda text: (text.casefold(), text)):
        inside = set(found[name])
        parts.append((name, found[name], [p for p in every if p not in inside]))
    bare = [position for position, names in enumerate(keys) if not names]
    if untagged and bare:
        parts.append((None, bare, [p for p in every if keys[p]]))
    return parts


def same_as_classes(keys: Sequence[Sequence[str]], truths: Sequence[str]) -> bool:
    """Tell whether the groups are the classes again: each group holds one class and each class one group.

    Args:
        keys: the keys of each measured image (none: the group of the images without a key).
        truths: the reference class of each image (for anomaly, its side).

    Returns:
        True when there are several groups and they match the classes one to one: the split then repeats
        the measure per class (an import folder per class).
    """
    classes_of: dict[str | None, set[str]] = {}
    groups_of: dict[str, set[str | None]] = {}
    for names, truth in zip(keys, truths, strict=True):
        named: Sequence[str | None] = names if names else (None,)
        for name in named:
            classes_of.setdefault(name, set()).add(truth)
            groups_of.setdefault(truth, set()).add(name)
    one_to_one = all(len(one) == 1 for one in classes_of.values()) and all(
        len(one) == 1 for one in groups_of.values()
    )
    return len(classes_of) > 1 and one_to_one


def object_parts(
    keys: Sequence[Sequence[str]] | None, count: int, untagged: bool
) -> list[tuple[str | None, ObjectPart, ObjectPart]]:
    """Give the groups of a measure of objects: by size (``keys`` None) or by the keys of the images.

    Args:
        keys: the keys of each measured image, or None to group by object size.
        count: how many images were measured.
        untagged: add a group for the images without any key (``image_parts``).

    Returns:
        ``(key, group, rest)`` per group.
    """
    every = np.ones(count, dtype=bool)
    if keys is None:
        return [
            (
                name,
                ObjectPart(every, (size,)),
                ObjectPart(every, tuple(s for s in range(len(SIZES)) if s != size)),
            )
            for size, name in enumerate(SIZES)
        ]
    parts: list[tuple[str | None, ObjectPart, ObjectPart]] = []
    for key, inside, _ in image_parts(keys, untagged):
        here = np.zeros(count, dtype=bool)
        here[inside] = True
        parts.append((key, ObjectPart(here), ObjectPart(~here)))
    return parts
