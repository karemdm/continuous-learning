"""Measure a head of several classes per image on the images kept to measure.

Per class: the images that show it (``n``), the classes given right (``tp``), given wrongly (``fp``) and
missed (``fn``), precision, recall, F1 and average precision. Over all classes: the micro averages (every
decision of every class counts once), the macro F1 and the mean average precision (every class counts the
same), the share of images whose classes are all right (subset accuracy) and the share of wrong decisions
(Hamming loss). A class shown by fewer than ``FLOOR_PER_CLASS`` images makes the averages "not enough data",
as for one class per image (``measure.py``).
"""

from collections.abc import Sequence

import numpy as np

from continuous_learning.core.storage import JsonObject
from continuous_learning.ml.measure.measure import FLOOR_PER_CLASS, MEASURED, NO_REFERENCE, NOT_ENOUGH_DATA


def average_precision(truth: np.ndarray, probability: np.ndarray) -> float | None:
    """Give the average precision of one class (the area under its precision-recall steps).

    Images with the same probability are one step, so the result does not depend on their order.

    Args:
        truth: whether each image shows the class.
        probability: the probability of the class.

    Returns:
        The sum over the steps of the gain in recall times the precision at that step; None without an
        image that shows the class.
    """
    if not truth.any():
        return None
    order = np.argsort(-probability, kind="stable")
    ends = np.flatnonzero(np.append(probability[order][1:] < probability[order][:-1], True))
    found = np.cumsum(truth[order])[ends]
    gained = np.diff(found, prepend=0)
    return float((gained * found / (ends + 1)).sum() / truth.sum())


def ratio(top: float, bottom: float) -> float | None:
    """Divide, or give None when there is nothing to divide by.

    Args:
        top: the numerator.
        bottom: the denominator.

    Returns:
        The ratio, or None for a zero denominator.
    """
    return None if bottom == 0 else float(top / bottom)


def class_row(name: str, truth: np.ndarray, answers: np.ndarray, probability: np.ndarray) -> JsonObject:
    """Count the scores of one class.

    Args:
        name: the class id.
        truth: whether each image shows the class.
        answers: whether the model gave the class.
        probability: the probability of the class.

    Returns:
        ``class``, ``n`` (images that show it), ``enough``, ``tp``, ``fp`` (extra), ``fn`` (missed),
        ``precision``, ``recall``, ``f1`` and ``ap``.
    """
    hits = int((truth & answers).sum())
    extra = int((~truth & answers).sum())
    missed = int((truth & ~answers).sum())
    shown = int(truth.sum())
    return {
        "class": name,
        "n": shown,
        "enough": shown >= FLOOR_PER_CLASS,
        "tp": hits,
        "fp": extra,
        "fn": missed,
        "precision": ratio(hits, hits + extra),
        "recall": ratio(hits, shown),
        "f1": ratio(2 * hits, 2 * hits + extra + missed),
        "ap": average_precision(truth, probability),
    }


def multi_measure(
    classes: Sequence[str], truth: np.ndarray, answers: np.ndarray, probability: np.ndarray
) -> JsonObject:
    """Measure the classes a model gives the images kept to measure against the classes they have.

    Args:
        classes: the class ids of the columns.
        truth: ``(n, classes)`` booleans: the classes of each image kept to measure.
        answers: ``(n, classes)`` booleans: the classes the model gave (``crossfit_answers``).
        probability: ``(n, classes)`` probabilities, for the average precision.

    Returns:
        ``{source, status, n, floor, classes}`` and, when every class reaches the floor, ``micro_f1``,
        ``macro_f1``, ``micro_precision``, ``micro_recall``, ``mean_ap``, ``subset_accuracy`` and
        ``hamming_loss``.
    """
    rows = [class_row(name, truth[:, k], answers[:, k], probability[:, k]) for k, name in enumerate(classes)]
    count = int(truth.shape[0])
    result: JsonObject = {
        "source": "reference",
        "multi_label": True,
        "n": count,
        "floor": FLOOR_PER_CLASS,
        "status": NO_REFERENCE if not count else MEASURED,
        "classes": rows,
    }
    if not count:
        return result
    if not all(row["enough"] for row in rows):
        result["status"] = NOT_ENOUGH_DATA
        return result
    hits = sum(int(row["tp"]) for row in rows)
    extra = sum(int(row["fp"]) for row in rows)
    missed = sum(int(row["fn"]) for row in rows)
    result.update(
        micro_precision=ratio(hits, hits + extra),
        micro_recall=ratio(hits, hits + missed),
        micro_f1=ratio(2 * hits, 2 * hits + extra + missed),
        macro_f1=float(np.mean([row["f1"] or 0.0 for row in rows])),
        mean_ap=float(np.mean([row["ap"] or 0.0 for row in rows])),
        subset_accuracy=float((truth == answers).all(axis=1).mean()),
        hamming_loss=float((truth != answers).mean()),
    )
    return result
