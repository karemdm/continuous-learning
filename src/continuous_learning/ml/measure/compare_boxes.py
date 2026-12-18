"""Compare two versions of boxes on the same reference images: is B better than A on mAP50? (NumPy only).

It is the detection counterpart of ``ml/measure/compare.py`` and follows the same rules:

- **Common images**: the reference images still in the evaluation that **both** versions answered, capped to
  the frozen, stratified subset of Measure (``evaluation_subset``, at most ``SUBSET_CAP`` images, picked by a
  hash of the id so the order never matters). ``subset`` says how many common images there were.
- **The boxes of Measure**: each version is read from the boxes its measure scored, before the score
  threshold (``measured_boxes.py``), never from its answers, so its mAP50 and recall are the ones of Measure.
- **Classes known to both** versions only: a class one version never had is listed apart (``only_in``), never
  counted as an AP of 0 for the other. A class a version knows but never predicts is a valid 0.
- **Verdict**: a **paired** group bootstrap of mAP50 (IoU 0.5 only) of B minus A: the near-duplicate groups
  are resampled with replacement with **one** draw shared by both versions (seeded), and the 95% percentile
  interval of the difference decides ``better``, ``worse`` or ``no_clear_difference``; ``not_enough_data``
  when a class has fewer than ``FLOOR_PER_CLASS`` common reference boxes. ``n`` and ``groups`` always come
  with it. The per-class differences come from the same draws.
- **Discordant boxes**: ``better`` also needs at least ``DISCORDANT_FLOOR`` reference boxes found by B and
  not by A at their saved thresholds (and ``worse`` as many found by A and not by B); otherwise the verdict is
  ``no_clear_difference`` with ``blocked`` true.
- **Recall** at the saved threshold of each version (what a person sees in Review) is given with a paired
  interval of its difference; it never decides the verdict.
- ``approximate`` is set with fewer than ``APPROXIMATE_BELOW`` images or groups: the percentile bootstrap is
  then optimistic.

The interval covers only the choice of the reference images, not the variation of training or the choice of
the threshold.
"""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import NamedTuple, Protocol

import numpy as np

from continuous_learning.core.errors_ml import ModelsNotComparable
from continuous_learning.core.storage import JsonObject
from continuous_learning.ml.detection.box_matching import (
    ClassMatches,
    Detection,
    ImageBoxes,
    interpolated_ap,
    match_dataset,
)
from continuous_learning.ml.measure.boxes import (
    DEFAULT_SCORE_THRESHOLD,
    SMALL_CLASS,
    SMALL_TOTAL,
    SUBSET_CAP,
    bootstrap_weights,
    counts_at,
    evaluation_subset,
    resampled_ap,
)
from continuous_learning.ml.measure.compare import (
    BETTER,
    NO_CLEAR_DIFFERENCE,
    NOT_ENOUGH_DATA,
    WORSE,
    verdict_of,
)
from continuous_learning.ml.measure.measure import (
    FLOOR_PER_CLASS,
    RESAMPLES,
    SEED,
    estimate,
    interval,
    number,
)

IOU = 0.5
DISCORDANT_FLOOR = 6  # reference boxes found by one version only, needed for a verdict that is not "no clear"
APPROXIMATE_BELOW = 30  # fewer images or groups than this: the percentile bootstrap is optimistic
# changes when the numbers of a comparison change (the cache key holds it); 2: near-copies of examples out
METHOD = 2

Found = set[tuple[int, str, int]]


class Steps(Protocol):
    """What reports the progress of a comparison and tells it to stop (a ``JobContext``)."""

    def progress(self, done: int, total: int, unit: str = "items") -> None:
        """Report the progress.

        Args:
            done: the steps done.
            total: all the steps.
            unit: what the steps count.
        """

    def cancelled(self) -> bool:
        """Tell whether the comparison must stop.

        Returns:
            True when it was cancelled.
        """


@dataclass(frozen=True)
class BoxSide:
    """One version of a comparison of boxes.

    Attributes:
        card: the card of the version.
        answers: image id to the boxes its measure scored (``{"boxes": [{class, bbox, score}, ...]}``,
            ``measured_boxes.py``).
    """

    card: JsonObject
    answers: Mapping[str, JsonObject]

    @property
    def number(self) -> int:
        """Give the number of the version.

        Returns:
            The number.
        """
        return int(self.card["number"])

    @property
    def classes(self) -> frozenset[str]:
        """Give the classes the version knows.

        Returns:
            The class names of its card.
        """
        return frozenset(str(name) for name in self.card.get("classes") or [])

    @property
    def threshold(self) -> float:
        """Give the saved score threshold of the version.

        Returns:
            The threshold of its measure, else of its parameters, else the default of the core.
        """
        return saved_threshold(self.card)


def saved_threshold(card: JsonObject) -> float:
    """Give the score threshold a version of boxes was saved with.

    A parameter left at ``auto`` is not a number: the value the family tuned for it is read instead.

    Args:
        card: the card of the version.

    Returns:
        The threshold of its measure, else the tuned one, else the number of its parameters, else
        ``DEFAULT_SCORE_THRESHOLD``.
    """
    candidates = (
        card.get("measure", {}).get("score_threshold"),
        (card.get("tuned") or {}).get("score_threshold"),
        card.get("params", {}).get("score_threshold"),
    )
    for value in candidates:
        if isinstance(value, int | float) and not isinstance(value, bool) and value > 0:
            return float(value)
    return DEFAULT_SCORE_THRESHOLD


def common_images(
    references: Sequence[ImageBoxes], first: Mapping[str, JsonObject], second: Mapping[str, JsonObject]
) -> list[ImageBoxes]:
    """Keep the reference images both versions answered.

    Args:
        references: the reference images (their predictions are ignored).
        first: the answers of version A.
        second: the answers of version B.

    Returns:
        The images answered by both, in the order given.
    """
    return [image for image in references if image.image_id in first and image.image_id in second]


def only_classes(images: Sequence[ImageBoxes], classes: frozenset[str]) -> list[ImageBoxes]:
    """Drop the reference boxes and the predictions of the classes not compared.

    Args:
        images: the images.
        classes: the classes kept.

    Returns:
        The same images with only the boxes of those classes.
    """
    return [
        replace(
            image,
            references=[item for item in image.references if item.label in classes],
            predictions=[item for item in image.predictions if item.label in classes],
        )
        for image in images
    ]


def with_answers(images: Sequence[ImageBoxes], answers: Mapping[str, JsonObject]) -> list[ImageBoxes]:
    """Give each image the boxes a version answered for it.

    Args:
        images: the reference images.
        answers: image id to the answer of the version.

    Returns:
        The images with the predictions of that version.
    """
    return [
        replace(
            image,
            predictions=[
                Detection(str(item["class"]), item["bbox"], float(item["score"]))
                for item in answers.get(image.image_id, {}).get("boxes", [])
            ],
        )
        for image in images
    ]


def found_boxes(match: ClassMatches, threshold: float) -> Found:
    """List the reference boxes a version found at IoU 0.5 among its predictions that pass the score.

    Args:
        match: the matched predictions of a class (matched at IoU 0.5 first).
        threshold: the least score that counts.

    Returns:
        ``(image, class, reference)`` of each found reference box.
    """
    partner = match.reference[0]
    hit = (match.score >= threshold) & (partner >= 0)
    return {
        (int(image), match.label, int(box)) for image, box in zip(match.image[hit], partner[hit], strict=True)
    }


def point_ap(match: ClassMatches) -> float:
    """Give the AP at IoU 0.5 of a class on the images themselves.

    Args:
        match: the matched predictions of the class.

    Returns:
        The AP (NaN without a reference box).
    """
    return float(interpolated_ap(match.matched[:1], int(match.references.sum()), match.ignored[:1])[0])


def paired(value: float, sampled_a: np.ndarray, sampled_b: np.ndarray) -> JsonObject:
    """Write a difference B minus A with the 95% interval of the paired draws.

    Args:
        value: the difference on the images themselves.
        sampled_a: ``(resamples,)`` the value of A on each draw.
        sampled_b: ``(resamples,)`` the value of B on each draw.

    Returns:
        ``{value, low, high}``.
    """
    low, high = interval(sampled_b - sampled_a)
    return estimate(value, float(low), float(high))


def recall_of(
    true_positive: np.ndarray, references: np.ndarray, weights: np.ndarray
) -> tuple[float, np.ndarray]:
    """Give a recall on the images and on each draw.

    Args:
        true_positive: ``(images,)`` the reference boxes found.
        references: ``(images,)`` the reference boxes.
        weights: ``(resamples, images)`` the draws.

    Returns:
        The recall and ``(resamples,)`` its value on each draw (NaN for a draw without a reference box).
    """
    drawn = weights @ references
    with np.errstate(divide="ignore", invalid="ignore"):
        sampled = np.where(drawn > 0, (weights @ true_positive) / drawn, np.nan)
    return float(true_positive.sum() / references.sum()), sampled


def guarded(verdict: str, discordant: JsonObject) -> tuple[str, bool]:
    """Hold back a verdict that too few discordant reference boxes support.

    Args:
        verdict: the verdict of the interval.
        discordant: ``{b_only, a_only}``, the reference boxes found by one version only.

    Returns:
        The verdict (``no_clear_difference`` when held back) and whether it was held back.
    """
    if verdict == BETTER and int(discordant["b_only"]) < DISCORDANT_FLOOR:
        return NO_CLEAR_DIFFERENCE, True
    if verdict == WORSE and int(discordant["a_only"]) < DISCORDANT_FLOOR:
        return NO_CLEAR_DIFFERENCE, True
    return verdict, False


def side_summary(side: BoxSide, map50: float | None, recall: float) -> JsonObject:
    """Describe one side of a comparison of boxes.

    Args:
        side: the version.
        map50: its mAP50 on the common images (None when it is not given).
        recall: its recall at its saved threshold on the common images.

    Returns:
        ``{model, family, variant, licence, map50, threshold, recall}``.
    """
    card = side.card
    return {
        "model": side.number,
        "family": card.get("family"),
        "variant": card.get("variant"),
        "licence": card.get("licence") or card.get("artefact", {}).get("licence"),
        "map50": None if map50 is None else number(map50),
        "threshold": number(side.threshold),
        "recall": number(recall),
    }


class ClassTally(NamedTuple):
    """What the loop over the classes gathers for the two versions.

    Attributes:
        rows: the row of each class.
        drawn_a: the resampled AP of version A of each class that has enough reference boxes.
        drawn_b: the same for version B.
        found_a: the reference boxes version A finds.
        found_b: the reference boxes version B finds.
        true_a: the reference boxes version A finds, per image.
        true_b: the same for version B.
        references: the reference boxes of each image.
    """

    rows: list[JsonObject]
    drawn_a: list[np.ndarray]
    drawn_b: list[np.ndarray]
    found_a: Found
    found_b: Found
    true_a: np.ndarray
    true_b: np.ndarray
    references: np.ndarray


def tally_classes(
    sizes: Mapping[str, int],
    matches_a: Mapping[str, ClassMatches],
    matches_b: Mapping[str, ClassMatches],
    first: BoxSide,
    second: BoxSide,
    weights: np.ndarray,
    images: int,
    steps: Steps | None,
) -> ClassTally | None:
    """Compare the two versions class by class: the AP of each with its interval and the boxes found.

    Args:
        sizes: the reference boxes of each class (the classes compared, in sorted order).
        matches_a: the matches of version A by class.
        matches_b: the matches of version B by class.
        first: version A.
        second: version B.
        weights: the bootstrap weights of the images.
        images: how many images are compared.
        steps: reports the progress (one step per class) and tells to stop.

    Returns:
        The tally, or None when cancelled.
    """
    labels = sorted(sizes)
    rows: list[JsonObject] = []
    drawn_a: list[np.ndarray] = []
    drawn_b: list[np.ndarray] = []
    found_a: Found = set()
    found_b: Found = set()
    true_a, true_b, boxes = np.zeros(images), np.zeros(images), np.zeros(images)
    for done, label in enumerate(labels):
        if steps is not None:
            if steps.cancelled():
                return None
            steps.progress(done, len(labels))
        match_a, match_b = matches_a[label], matches_b[label]
        found_a |= found_boxes(match_a, first.threshold)
        found_b |= found_boxes(match_b, second.threshold)
        true_a += counts_at(match_a, first.threshold)[0]
        true_b += counts_at(match_b, second.threshold)[0]
        boxes += match_a.references
        row: JsonObject = {
            "class": label,
            "images": int((match_a.references > 0).sum()),
            "instances": sizes[label],
            "enough": sizes[label] >= FLOOR_PER_CLASS,
        }
        rows.append(row)
        if not row["enough"]:
            continue
        sampled_a, sampled_b = resampled_ap(match_a, weights)[:, 0], resampled_ap(match_b, weights)[:, 0]
        drawn_a.append(sampled_a)
        drawn_b.append(sampled_b)
        ap_a, ap_b = point_ap(match_a), point_ap(match_b)
        row.update(a=number(ap_a), b=number(ap_b), difference=paired(ap_b - ap_a, sampled_a, sampled_b))
        row["verdict"] = verdict_of(float(row["difference"]["low"]), float(row["difference"]["high"]))
    if steps is not None:
        steps.progress(len(labels), len(labels))
    return ClassTally(rows, drawn_a, drawn_b, found_a, found_b, true_a, true_b, boxes)


def compared_result(
    sizes: Mapping[str, int],
    rows: list[JsonObject],
    common: int,
    used: int,
    group_count: int,
    groups_computed: bool,
    versions: tuple[BoxSide, BoxSide, frozenset[str]],
    sampling: tuple[int, int],
    recall: tuple[float, float, np.ndarray, np.ndarray],
    discordant: JsonObject,
) -> JsonObject:
    """Build the part of the answer that does not depend on the verdict.

    Args:
        sizes: the reference boxes of each class.
        rows: the row of each class.
        common: the images both versions answered.
        used: the images compared (a subset of ``common`` above the cap).
        group_count: the groups of the bootstrap.
        groups_computed: whether the near-duplicate groups of the project were computed.
        versions: version A, version B and the classes they share.
        sampling: the bootstrap resamples and the seed.
        recall: the recall of A and of B and their resampled recalls.
        discordant: the boxes only one version finds.

    Returns:
        The answer without ``a``, ``b``, ``difference`` and ``verdict``.
    """
    first, second, shared = versions
    resamples, seed = sampling
    recall_a, recall_b, recall_a_b, recall_b_b = recall
    total = sum(sizes.values())
    result: JsonObject = {
        "primary": "map50",
        "n": {"images": used, "instances": total},
        "subset": {"total": common, "used": used, "cap": SUBSET_CAP},
        "groups": group_count,
        "groups_computed": groups_computed,
        "approximate": used < APPROXIMATE_BELOW or group_count < APPROXIMATE_BELOW,
        "small_sample": total < SMALL_TOTAL or any(count < SMALL_CLASS for count in sizes.values()),
        "floor": FLOOR_PER_CLASS,
        "classes": rows,
        "only_in": {"a": sorted(first.classes - shared), "b": sorted(second.classes - shared)},
        "worse_on": [row["class"] for row in rows if row.get("verdict") == WORSE],
        "recall": {"difference": paired(recall_b - recall_a, recall_a_b, recall_b_b)},
        "discordant": discordant,
        "blocked": False,
        "iou": IOU,
        "resamples": resamples,
        "seed": seed,
        "method": METHOD,
    }
    return result


def compare_boxes(
    first: BoxSide,
    second: BoxSide,
    references: Sequence[ImageBoxes],
    groups_computed: bool,
    steps: Steps | None = None,
    resamples: int = RESAMPLES,
    seed: int = SEED,
) -> JsonObject | None:
    """Compare two versions of boxes on the reference images both answered.

    Args:
        first: version A (compared against).
        second: version B (judged).
        references: the reference images still in the evaluation, with their group (predictions ignored).
        groups_computed: whether the near-duplicate groups of the project were computed.
        steps: reports the progress (one step per class) and tells to stop.
        resamples: bootstrap resamples.
        seed: the seed of the subset and of the resampling.

    Returns:
        ``{a, b, primary, n, left_out, subset, groups, groups_computed, approximate, small_sample, floor,
        classes, only_in, worse_on, recall, discordant, blocked, verdict, iou, resamples, seed, method}``;
        ``difference`` (mAP50 of B minus A, ``{value, low, high}``) unless the verdict is ``not_enough_data``;
        ``a`` and ``b`` give their ``map50`` only then too. ``classes`` lists every compared class with
        reference boxes: ``images``, ``instances``, ``enough`` and, at or above the floor, ``a`` and ``b``
        (AP50), ``difference`` and ``verdict``. ``worse_on`` lists the classes whose interval is below 0.
        None when cancelled.

    Raises:
        ModelsNotComparable: ``no_common_classes`` when the versions share no class, ``no_common_reference``
            when no common image has a reference box of a shared class.
    """
    shared = first.classes & second.classes
    if not shared:
        raise ModelsNotComparable(first.number, second.number, "no_common_classes")
    common = common_images(references, first.answers, second.answers)
    used = evaluation_subset(only_classes(common, shared), SUBSET_CAP, seed)
    sizes = Counter(item.label for image in used for item in image.references if not item.difficult)
    left_out = sum(item.difficult for image in used for item in image.references)
    if not sizes:
        raise ModelsNotComparable(first.number, second.number, "no_common_reference")
    images_a = only_classes(with_answers(used, first.answers), shared)
    images_b = only_classes(with_answers(used, second.answers), shared)
    matches_a = {match.label: match for match in match_dataset(images_a, thresholds=(IOU,))}
    matches_b = {match.label: match for match in match_dataset(images_b, thresholds=(IOU,))}
    weights, group_count = bootstrap_weights(used, resamples, seed)
    labels = sorted(sizes)
    tally = tally_classes(sizes, matches_a, matches_b, first, second, weights, len(used), steps)
    if tally is None:
        return None
    rows, drawn_a, drawn_b = tally.rows, tally.drawn_a, tally.drawn_b
    recall_a, recall_a_b = recall_of(tally.true_a, tally.references, weights)
    recall_b, recall_b_b = recall_of(tally.true_b, tally.references, weights)
    discordant: JsonObject = {
        "b_only": len(tally.found_b - tally.found_a),
        "a_only": len(tally.found_a - tally.found_b),
        "floor": DISCORDANT_FLOOR,
    }
    result = compared_result(
        sizes,
        rows,
        len(common),
        len(used),
        group_count,
        groups_computed,
        (first, second, shared),
        (resamples, seed),
        (recall_a, recall_b, recall_a_b, recall_b_b),
        discordant,
    )
    result["left_out"] = left_out
    if any(not row["enough"] for row in rows):
        return {
            **result,
            "a": side_summary(first, None, recall_a),
            "b": side_summary(second, None, recall_b),
            "verdict": NOT_ENOUGH_DATA,
        }
    stacked_a, stacked_b = np.stack(drawn_a, axis=1), np.stack(drawn_b, axis=1)
    map_a = float(np.mean([point_ap(matches_a[label]) for label in labels]))
    map_b = float(np.mean([point_ap(matches_b[label]) for label in labels]))
    difference = paired(map_b - map_a, np.nanmean(stacked_a, axis=1), np.nanmean(stacked_b, axis=1))
    verdict, blocked = guarded(verdict_of(float(difference["low"]), float(difference["high"])), discordant)
    return {
        **result,
        "a": side_summary(first, map_a, recall_a),
        "b": side_summary(second, map_b, recall_b),
        "difference": difference,
        "verdict": verdict,
        "blocked": blocked,
    }
