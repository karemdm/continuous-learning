"""Measure a classifier on the reference labels: accuracy, macro-F1, recall per class, with a 95% interval.

NumPy only. The interval comes from a **group bootstrap**: the near-duplicate groups of the project
(``ml/core/groups.py``) are resampled with replacement (an image without a group is its own group), because
copies of one picture are not independent evidence. The resampling is seeded, so the same predictions give
the same interval. The point value is computed on the images themselves.

The floor (``FLOOR_PER_CLASS``, 10 reference images per class) decides whether a number is shown: with fewer
images in any class of the reference the measure says ``not_enough_data`` and keeps only the counts, and
the per-class table marks the classes below the floor. ``n`` always goes with every number.
"""

import warnings
from collections.abc import Sequence

import numpy as np

from continuous_learning.core.storage import JsonObject
from continuous_learning.ml.embeddings.heads import DONT_KNOW, LIKELY

MEASURED = "measured"
NOT_ENOUGH_DATA = "not_enough_data"
NO_REFERENCE = "none"
FLOOR_PER_CLASS = 10
RESAMPLES = 1000
SEED = 0
CONFIDENCE = 0.95


def confusion_metrics(confusion: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute the metrics of confusion matrices (rows are the truth, columns the answer).

    Args:
        confusion: counts, ``(..., k, k)``.

    Returns:
        The accuracy, the macro-F1 (over the classes that appear in the truth or in the answers), the
        balanced accuracy (macro recall over the classes in the truth) and the recall of each class (NaN for
        a class without truth), with the leading shape of the input.
    """
    true_positive = np.diagonal(confusion, axis1=-2, axis2=-1).astype(np.float64)
    truth = confusion.sum(axis=-1).astype(np.float64)
    answered = confusion.sum(axis=-2).astype(np.float64)
    total = truth.sum(axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        accuracy = true_positive.sum(axis=-1) / total
        denominator = truth + answered
        f1 = np.where(denominator > 0, 2.0 * true_positive / denominator, np.nan)
        recall = np.where(truth > 0, true_positive / truth, np.nan)
    with np.errstate(all="ignore"):
        macro = np.nanmean(f1, axis=-1)
        balanced = np.nanmean(recall, axis=-1)
    return accuracy, macro, balanced, recall


def interval(samples: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Give the percentile interval of resampled values.

    Args:
        samples: ``(resamples, ...)``.

    Returns:
        The lower and upper bounds along the first axis (NaN samples are ignored).
    """
    edge = (1.0 - CONFIDENCE) / 2.0 * 100.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # a class without images gives only NaN
        low, high = np.nanpercentile(samples, [edge, 100.0 - edge], axis=0)
    return low, high


def number(value: float) -> float | None:
    """Round a number for the card and turn NaN into None.

    Args:
        value: the number.

    Returns:
        The value rounded to 4 decimals, or None for NaN.
    """
    return None if np.isnan(value) else round(float(value), 4)


def estimate(value: float, low: float, high: float) -> JsonObject:
    """Write a value with its interval.

    Args:
        value: the value.
        low: the lower bound.
        high: the upper bound.

    Returns:
        ``{value, low, high}``.
    """
    return {"value": number(value), "low": number(low), "high": number(high)}


def measure(
    truth: Sequence[str],
    answered: Sequence[str],
    levels: Sequence[str],
    groups: Sequence[str],
    resamples: int = RESAMPLES,
    seed: int = SEED,
) -> JsonObject:
    """Measure the answers of a model against the reference classes.

    Args:
        truth: the reference class of each image.
        answered: the class the model gave to each image.
        levels: the level of each answer (``likely``, ``uncertain``, ``dont_know``).
        groups: the near-duplicate group of each image.
        resamples: bootstrap resamples.
        seed: the seed of the resampling.

    Returns:
        ``{source, status, n, floor, classes, ...}``: ``status`` is ``none`` without any reference image,
        ``not_enough_data`` when a class of the reference has fewer than ``FLOOR_PER_CLASS`` images (only the
        counts are then given) and ``measured`` otherwise, with ``accuracy``, ``macro_f1`` and
        ``balanced_accuracy`` (each ``{value, low, high}``), ``likely`` (how many answers are Likely, what
        share of the images that is and the accuracy on them), ``dont_know`` (how many), ``confusion`` (the
        ``classes`` of the matrix and its ``counts``: the truth in the rows, the answer in the columns),
        ``groups``,
        ``resamples`` and ``seed``. ``classes`` lists every class of the reference with ``n``, ``enough``
        and, when measured, its ``recall`` with interval.
    """
    count = len(truth)
    names = sorted(set(truth))
    per_class_n = {name: sum(1 for item in truth if item == name) for name in names}
    rows: list[JsonObject] = [
        {"class": name, "n": per_class_n[name], "enough": per_class_n[name] >= FLOOR_PER_CLASS}
        for name in names
    ]
    result: JsonObject = {
        "source": "reference",
        "n": count,
        "floor": FLOOR_PER_CLASS,
        "status": NO_REFERENCE if not count else MEASURED,
        "classes": rows,
    }
    if not count:
        return result
    if any(size < FLOOR_PER_CLASS for size in per_class_n.values()):
        result["status"] = NOT_ENOUGH_DATA
        return result
    labels = sorted(set(truth) | set(answered))
    position = {name: number_ for number_, name in enumerate(labels)}
    size = len(labels)
    cells = np.array([position[a] * size + position[b] for a, b in zip(truth, answered, strict=True)])
    _, group_index = np.unique(np.asarray(groups), return_inverse=True)
    group_count = int(group_index.max()) + 1
    by_group = np.zeros((group_count, size * size))
    np.add.at(by_group, (group_index, cells), 1.0)
    point = by_group.sum(axis=0).reshape(size, size)
    weights = np.random.default_rng(seed).multinomial(
        group_count, np.full(group_count, 1.0 / group_count), size=resamples
    )
    resampled = (weights @ by_group).reshape(resamples, size, size)
    accuracy, macro, balanced, recall = confusion_metrics(point)
    accuracy_b, macro_b, balanced_b, recall_b = confusion_metrics(resampled)
    bounds = {
        "accuracy": (accuracy, *interval(accuracy_b)),
        "macro_f1": (macro, *interval(macro_b)),
        "balanced_accuracy": (balanced, *interval(balanced_b)),
    }
    for key, (value, low, high) in bounds.items():
        result[key] = estimate(float(value), float(low), float(high))
    result["confusion"] = {"classes": labels, "counts": point.astype(int).tolist()}
    recall_low, recall_high = interval(recall_b)
    for entry in rows:
        column = position.get(str(entry["class"]))
        if column is not None:
            entry["recall"] = estimate(
                float(recall[column]), float(recall_low[column]), float(recall_high[column])
            )
    likely = [number_ for number_, level in enumerate(levels) if level == LIKELY]
    right = sum(1 for number_ in likely if truth[number_] == answered[number_])
    result["likely"] = {
        "n": len(likely),
        "share": number(len(likely) / count),
        "accuracy": number(right / len(likely)) if likely else None,
    }
    result["dont_know"] = {"n": sum(1 for level in levels if level == DONT_KNOW)}
    result.update(groups=group_count, resamples=resamples, seed=seed)
    return result
