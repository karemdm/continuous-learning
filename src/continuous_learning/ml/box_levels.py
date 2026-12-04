"""The levels of the boxes a detector suggests: *Likely* from a calibrated score, every other box *Uncertain*.

A detector gives each box a score; a person sees a level, never a number. The threshold from which a box is
Likely is calibrated on the validation images of the training and, for a family by example (no training,
``det-matching-ntt``), on the support images it scored leaving each image out (its own exemplars and
negatives removed, so out of sample like the leave-one-out answers of classification); never on the
reference images, which stay blind. With few support images the validation share alone holds a handful of
boxes, so without the support boxes no box could ever be Likely. The rule is the one of the classification
levels (``heads.margin_calibration``): going down from the best score, the threshold is the lowest score
at which the boxes kept so far are at least ``LIKELY_MIN_ANSWERS`` and the Wilson lower bound of their
share of right boxes is at least ``LIKELY_PRECISION``. Without such a score (too few boxes, or not precise
enough) no box is Likely.

Whether a validation box is right follows the open world of the labels (docs/models/README.md 2.4): a box
that matches a box of the person, same class and IoU of at least 0.5 (each person's box once, best score
first, as in the COCO matching of ``ml/box_matching.py``), is right; a box that matches nothing is wrong only
when the image is marked ``complete`` or its class is marked absent there. Otherwise nobody knows whether the
object is there, and the box does not count.
"""

from collections.abc import Mapping, Sequence

import numpy as np

from continuous_learning.core.storage import JsonObject
from continuous_learning.ml.box_matching import (
    MAX_DETECTIONS,
    Detection,
    ImageBoxes,
    Reference,
    match_image_class,
)
from continuous_learning.ml.box_predictions import PredictedBox
from continuous_learning.ml.heads import (
    LIKELY,
    LIKELY_MIN_ANSWERS,
    LIKELY_OK,
    LIKELY_PRECISION,
    LIKELY_TOO_FEW,
    LIKELY_UNREACHABLE,
    UNCERTAIN,
    wilson_lower,
)

IOU = 0.5
LEVEL_RULE = (
    "likely: box score, threshold calibrated on the validation boxes and the support boxes scored "
    "leaving each image out (Wilson lower bound of the share of right boxes, box_levels.score_calibration)"
)


def validation_outcomes(
    lines: Sequence[JsonObject], predictions: Mapping[str, Sequence[PredictedBox]]
) -> tuple[np.ndarray, np.ndarray]:
    """Tell which predicted boxes of the validation images are right, where it is known.

    Args:
        lines: the dataset view lines of the validation images (``{image_id, objects, absent, complete}``).
        predictions: image id to its predicted boxes (after the threshold and NMS).

    Returns:
        The scores of the boxes whose outcome is known and, for each, 1 when right and 0 when wrong.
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
            known = bool(line["complete"]) or label in negative
            for score, matched in zip(found, partner[0], strict=True):
                if matched >= 0 or known:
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
        threshold) and ``precision`` (their share of right boxes).
    """
    if len(scores) < LIKELY_MIN_ANSWERS:
        return float("inf"), {"status": LIKELY_TOO_FEW, "answers": int(len(scores)), "precision": None}
    order = np.argsort(-scores, kind="stable")
    ranked = scores[order]
    count = np.arange(1, len(scores) + 1)
    hits = np.cumsum(right[order])
    group_end = np.append(ranked[1:] < ranked[:-1], True)
    valid = np.flatnonzero(
        group_end & (count >= LIKELY_MIN_ANSWERS) & (wilson_lower(hits, count) >= LIKELY_PRECISION)
    )
    if not len(valid):
        return float("inf"), {"status": LIKELY_UNREACHABLE, "answers": 0, "precision": None}
    last = int(valid[-1])
    return float(ranked[last]), {
        "status": LIKELY_OK,
        "answers": int(count[last]),
        "precision": round(float(hits[last] / count[last]), 4),
    }


def level_of(score: float, threshold: float) -> str:
    """Give the level of a box.

    Args:
        score: its score.
        threshold: the calibrated threshold.

    Returns:
        ``likely`` from the threshold, else ``uncertain``.
    """
    return LIKELY if score >= threshold else UNCERTAIN
