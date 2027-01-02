"""The levels of the boxes a detector suggests: *Likely* from a calibrated score, every other box *Uncertain*.

A detector gives each box a score; a person sees its level with the score beside it, never a percentage. The
threshold from which a box is
Likely is calibrated on the validation images of the training and, for a family by example (no training,
``det-matching-ntt``), on the support images it scored leaving each image out (its own exemplars and
negatives removed, so out of sample like the leave-one-out answers of classification); never on the
reference images, which stay blind. With few support images the validation share alone holds a handful of
boxes, so without the support boxes no box could ever be Likely. The rule is the one of the classification
levels (``heads.likely_cutoff``): going down from the best score, the thresholds are tested as two fixed
sequences (the second starting where one wrong box can pass), each kept up to the last score before the
first one at which the Wilson lower bound of the share of right boxes kept so far falls under
``LIKELY_PRECISION``, and the lower threshold wins. Taking the lowest passing score anywhere
would pick a lucky one on the same boxes and miss the promised share on new boxes. Without such a score
(too few boxes, or not precise enough) no box is Likely.

Whether a validation box is right follows the open world of the labels (docs/models/README.md 2.4): a box
that matches a box of the person, same class and IoU of at least 0.5 (each person's box once, best score
first, as in the COCO matching of ``ml/detection/box_matching.py``), is right; a box that matches nothing is
wrong only when the image is marked ``complete`` or its class is marked absent there. A box counts only
where its outcome would be known whatever it is: on an image marked complete, or of a class marked absent
there. On any other image a wrong box cannot be seen, so counting its right boxes alone would make the boxes
look right more often than they are and the promised share of right Likely boxes would not hold.

When no score qualifies, ``missing_images`` gives the screen a hint of how many more images marked complete
would be enough if the boxes stay as they are; it never changes the rule.
"""

from collections.abc import Mapping, Sequence

import numpy as np

from continuous_learning.core.storage import JsonObject
from continuous_learning.labeling.classes.review import LIKELY, UNCERTAIN
from continuous_learning.ml.detection.box_matching import (
    MAX_DETECTIONS,
    Detection,
    ImageBoxes,
    Reference,
    match_image_class,
)
from continuous_learning.ml.detection.box_predictions import PredictedBox
from continuous_learning.ml.embeddings.heads import (
    LIKELY_CHAIN_Z,
    LIKELY_MIN_ANSWERS,
    LIKELY_OK,
    LIKELY_PRECISION,
    LIKELY_TOO_FEW,
    LIKELY_UNREACHABLE,
    first_passing_count,
    likely_cutoff,
    wilson_lower,
)

IOU = 0.5
OUTLOOK_MAX_ANSWERS = 100_000  # the most boxes the hint of ``missing_images`` looks at
OUTLOOK_MAX_IMAGES = 1000  # above this the hint gives no number
LEVEL_RULE = (
    "likely: box score, threshold calibrated on the validation boxes and the support boxes scored "
    "leaving each image out, on images marked complete or classes marked absent (Wilson lower bound of the "
    "share of right boxes, box_levels.score_calibration)"
)


def validation_outcomes(
    lines: Sequence[JsonObject], predictions: Mapping[str, Sequence[PredictedBox]]
) -> tuple[np.ndarray, np.ndarray]:
    """Tell which predicted boxes of the validation images are right, where a wrong box would be seen too.

    Args:
        lines: the dataset view lines of the validation images (``{image_id, objects, absent, complete}``).
        predictions: image id to its predicted boxes (after the threshold and NMS).

    Returns:
        The scores of the boxes of the images marked complete and of the classes marked absent and, for
        each, 1 when right and 0 when wrong. A box of another image does not count, even when it matches:
        only its right boxes could be seen there.
    """
    scores: list[float] = []
    right: list[int] = []
    for line in lines:
        boxes = predictions.get(str(line["image_id"]), ())
        image = ImageBoxes(
            str(line["image_id"]),
            [Reference(str(item["class"]), item["bbox"]) for item in line["objects"]],
            [Detection(item.class_id, item.bbox, item.score) for item in boxes],
        )
        negative = set(line["absent"])
        for label in sorted({item.class_id for item in boxes}):
            _, found, partner, _ = match_image_class(image, label, (IOU,), MAX_DETECTIONS)
            if not (line["complete"] or label in negative):
                continue  # only its right boxes could be seen: counting them would flatter the boxes
            for score, matched in zip(found, partner[0], strict=True):
                scores.append(float(score))
                right.append(int(matched >= 0))
    return np.array(scores, dtype=np.float64), np.array(right, dtype=np.int64)


def calibration_outcomes(*parts: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Join the known outcomes of several sets of boxes (the validation and the held-out support).

    Args:
        parts: each the scores and the right flags of ``validation_outcomes``.

    Returns:
        The scores and the right flags of every part, in order.
    """
    if not parts:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.int64)
    scores = np.concatenate([part[0] for part in parts]).astype(np.float64)
    right = np.concatenate([part[1] for part in parts]).astype(np.int64)
    return scores, right


def score_calibration(scores: np.ndarray, right: np.ndarray) -> tuple[float, JsonObject]:
    """Find the score from which a box is Likely.

    Args:
        scores: the scores of the validation boxes whose outcome is known.
        right: 1 for a right box, 0 for a wrong one.

    Returns:
        The threshold (infinity when no box can be Likely) and what the calibration found: ``status``
        (``calibrated``, ``too_few_examples`` or ``unreachable``), ``answers`` (the boxes at or above the
        threshold) and ``precision`` (their share of right boxes). Fewer boxes than even all right ones
        would need (``first_passing_count``) are too few, not unreachable: more checked images can still
        bring Likely.
    """
    if len(scores) < max(LIKELY_MIN_ANSWERS, first_passing_count()):
        return float("inf"), {"status": LIKELY_TOO_FEW, "answers": int(len(scores)), "precision": None}
    order = np.argsort(-scores, kind="stable")
    ranked = scores[order]
    hits = np.cumsum(right[order])
    last = likely_cutoff(ranked, hits)
    if last is None:
        return float("inf"), {"status": LIKELY_UNREACHABLE, "answers": 0, "precision": None}
    return float(ranked[last]), {
        "status": LIKELY_OK,
        "answers": last + 1,
        "precision": round(float(hits[last] / (last + 1)), 4),
    }


def needed_answers(share: float, least: int) -> int | None:
    """Give how many boxes a share of right boxes needs for its Wilson lower bound to reach the precision.

    The bound is the one of the first sequence of ``heads.likely_cutoff``, the most favourable.

    Args:
        share: the share of right boxes, kept as it is.
        least: the boxes there are already (the count never goes below ``LIKELY_MIN_ANSWERS``).

    Returns:
        The smallest count from ``least`` whose lower bound is at least ``LIKELY_PRECISION``; None when the
        share is not above it (no number of boxes is enough) or the count passes ``OUTLOOK_MAX_ANSWERS``.
    """
    if share <= LIKELY_PRECISION:
        return None
    totals = np.arange(max(least, LIKELY_MIN_ANSWERS), OUTLOOK_MAX_ANSWERS + 1, dtype=np.float64)
    passing = np.flatnonzero(wilson_lower(share * totals, totals, LIKELY_CHAIN_Z[0]) >= LIKELY_PRECISION)
    return int(totals[passing[0]]) if len(passing) else None


def missing_images(scores: np.ndarray, right: np.ndarray, images: int) -> int | None:
    """Say about how many more checked images would let Likely be calibrated, if the boxes stay as they are.

    Only a hint for the screen, never part of the rule: for each score going down from the best, the boxes
    from it up keep their share of right boxes and their share of all the boxes, and grow with the images at
    the rate measured so far (counted boxes per image marked complete); the smallest number of
    images that brings one of them to the rule of ``score_calibration`` wins. It is the most favourable case
    (the best part of the ranking kept as it is), so the screen calls it an estimate.

    Args:
        scores: the scores of the calibration boxes whose outcome is known.
        right: 1 for a right box, 0 for a wrong one.
        images: the images whose boxes can count (marked complete or with a class marked absent), in the
            validation and the support.

    Returns:
        The images to add (at least 1); None when no box is known yet, when no score has a share of right
        boxes above ``LIKELY_PRECISION`` (more images of the same kind would not be enough) or when the
        number passes ``OUTLOOK_MAX_IMAGES``.
    """
    total = len(scores)
    if total == 0 or images <= 0:
        return None
    order = np.argsort(-scores, kind="stable")
    ranked = scores[order]
    hits = np.cumsum(right[order])
    best: float | None = None
    for end in np.flatnonzero(np.append(ranked[1:] < ranked[:-1], True)):
        count = int(end) + 1
        needed = needed_answers(float(hits[end]) / count, count)
        if needed is not None:
            boxes = needed * total / count  # all the boxes, so that the ones from this score up are enough
            best = boxes if best is None else min(best, boxes)
    if best is None:
        return None
    more = max(1, int(np.ceil((best - total) * images / total - 1e-9)))
    return more if more <= OUTLOOK_MAX_IMAGES else None


def wrong_too_often(scores: np.ndarray, right: np.ndarray) -> bool:
    """Tell whether even the best boxes are wrong too often for more images of the same kind to bring Likely.

    It is the reason ``missing_images`` gives no number when no score has, from it up, a share of right boxes
    above ``LIKELY_PRECISION``; the screen then says that, not that the images are too few.

    Args:
        scores: the scores of the calibration boxes whose outcome is known.
        right: 1 for a right box, 0 for a wrong one.

    Returns:
        True when some box is known and no score has a share of right boxes above ``LIKELY_PRECISION``.
    """
    if len(scores) == 0:
        return False
    order = np.argsort(-scores, kind="stable")
    ranked = scores[order]
    ends = np.flatnonzero(np.append(ranked[1:] < ranked[:-1], True))
    shares = np.cumsum(right[order])[ends] / (ends + 1)
    return not bool(np.any(shares > LIKELY_PRECISION))


def level_of(score: float, threshold: float) -> str:
    """Give the level of a box.

    Args:
        score: its score.
        threshold: the calibrated threshold.

    Returns:
        ``likely`` from the threshold, else ``uncertain``.
    """
    return LIKELY if score >= threshold else UNCERTAIN
