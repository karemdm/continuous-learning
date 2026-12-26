"""Measure a classifier on the reference labels: accuracy, macro-F1, per-class scores, with a 95% interval.

The scores of each class are its recall, precision and F1.

NumPy only. The interval comes from a **group bootstrap**: the near-duplicate groups of the project
(``data/groups.py``) are resampled with replacement (an image without a group is its own group), because
copies of one picture are not independent evidence. The resampling is seeded, so the same predictions give
the same interval. The point value is computed on the images themselves.

**When the draws cannot vary.** If every answer is right (or every one wrong), every resample is again all
right, so the percentile interval is ``value-value``: it reads as certain when it only says that the draws had
nothing to vary. Where the percentile interval has no width, ``steady_interval`` gives instead the **Wilson
score interval** (95%) of the value as a share of the groups the number is counted on: 30 of 30 right in 28
groups gives 0.88 to 1.00, 10 of 10 gives 0.72 to 1.00 (the figure of docs/RESEARCH.md). The estimate then
says so (``bound``: ``wilson``). For a share of images (accuracy, recall) this is the interval of a binomial
share counted on independent groups; for macro-F1 and balanced accuracy, which are not a share, it is the same
bound used as an approximation [Estimate].

The floor (``FLOOR_PER_CLASS``, 10 reference images per class) decides whether a number is shown: with fewer
images in any class of the reference, or a class of the model with no reference image at all, the measure
says ``not_enough_data`` and keeps only the counts, and the per-class table marks the classes below the floor.
``n`` always goes with every number.
"""

import warnings
from collections.abc import Sequence

import numpy as np

from continuous_learning.core.storage import JsonObject
from continuous_learning.labeling.classes.review import DONT_KNOW, LIKELY
from continuous_learning.ml.embeddings.heads import LIKELY_MIN_ANSWERS, LIKELY_PRECISION
from continuous_learning.ml.measure.primary import MACRO_F1

MEASURED = "measured"
NOT_ENOUGH_DATA = "not_enough_data"
NO_REFERENCE = "none"
FLOOR_PER_CLASS = 10
RESAMPLES = 1000
SEED = 0
CONFIDENCE = 0.95
Z = 1.959964  # the two-sided normal quantile of CONFIDENCE, for the Wilson interval
WILSON = "wilson"  # ``bound`` of an estimate whose interval is the Wilson interval (the draws did not vary)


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


def class_metrics(confusion: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute the recall, precision and F1 of each class of confusion matrices (rows truth, columns answer).

    Args:
        confusion: counts, ``(..., k, k)``.

    Returns:
        The recall (NaN for a class without truth), the precision (NaN for a class never answered) and the F1
        (NaN for a class in neither) of each class, ``(..., k)``.
    """
    true_positive = np.diagonal(confusion, axis1=-2, axis2=-1).astype(np.float64)
    truth = confusion.sum(axis=-1).astype(np.float64)
    answered = confusion.sum(axis=-2).astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        recall = np.where(truth > 0, true_positive / truth, np.nan)
        precision = np.where(answered > 0, true_positive / answered, np.nan)
        f1 = np.where(truth + answered > 0, 2.0 * true_positive / (truth + answered), np.nan)
    return recall, precision, f1


def class_scores(
    by_group: np.ndarray, point: np.ndarray, resampled: np.ndarray
) -> dict[str, list[JsonObject]]:
    """Give the recall, precision and F1 of each class with their interval.

    Each number is counted on the groups that hold its images: the images of the class for recall, the images
    answered as the class for precision, either for F1 (``steady_interval``, the Wilson interval on those
    groups where the resamples never vary).

    Args:
        by_group: ``(groups, k, k)`` the confusion counts of each near-duplicate group.
        point: ``(k, k)`` the confusion matrix of the images themselves.
        resampled: ``(resamples, k, k)`` the bootstrap confusion matrices.

    Returns:
        ``recall``, ``precision`` and ``f1``, each a list of ``estimate`` in the order of the classes.
    """
    truth_groups = by_group.sum(axis=2) > 0
    answer_groups = by_group.sum(axis=1) > 0
    units = {
        "recall": truth_groups.sum(axis=0),
        "precision": answer_groups.sum(axis=0),
        "f1": (truth_groups | answer_groups).sum(axis=0),
    }
    found: dict[str, list[JsonObject]] = {}
    for key, value, samples in zip(units, class_metrics(point), class_metrics(resampled), strict=True):
        low, high, steady = steady_interval(samples, value, units[key])
        found[key] = [
            estimate(float(value[column]), float(low[column]), float(high[column]), bool(steady[column]))
            for column in range(len(value))
        ]
    return found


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


def wilson_interval(share: np.ndarray, count: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Give the Wilson score interval (two-sided, ``CONFIDENCE``) of shares.

    Args:
        share: the observed shares, in [0, 1].
        count: how many independent units each share is counted on (above 0).

    Returns:
        The lower and upper bounds, in [0, 1].
    """
    p = np.clip(np.asarray(share, dtype=np.float64), 0.0, 1.0)
    n = np.asarray(count, dtype=np.float64)
    z2 = Z * Z
    scale = 1.0 + z2 / n
    centre = (p + z2 / (2.0 * n)) / scale
    half = Z * np.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n)) / scale
    return np.clip(centre - half, 0.0, 1.0), np.clip(centre + half, 0.0, 1.0)


def steady_interval(
    samples: np.ndarray, value: np.ndarray | float, units: np.ndarray | int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Give the percentile interval, or the Wilson interval where the percentile interval has no width.

    Every resample gives the same number when every answer is right (or wrong), or when the images of a class
    are in one group; a range of no width would then read as a certain number. There the interval is the
    Wilson score interval of the value as a share of ``units`` groups.

    Args:
        samples: ``(resamples, ...)`` the resampled values of numbers in [0, 1].
        value: ``(...)`` the values on the images themselves.
        units: ``(...)`` (or one for all) the groups each number is counted on.

    Returns:
        The lower bounds, the upper bounds and, for each number, whether its interval is the Wilson one.
    """
    low, high = interval(samples)
    point = np.asarray(value, dtype=np.float64)
    groups = np.broadcast_to(np.asarray(units, dtype=np.float64), point.shape)
    with np.errstate(invalid="ignore"):
        steady = np.isfinite(point) & (groups > 0) & np.isfinite(low) & (np.abs(high - low) < 1e-12)
    wide_low, wide_high = wilson_interval(np.nan_to_num(point), np.maximum(groups, 1.0))
    return np.where(steady, wide_low, low), np.where(steady, wide_high, high), steady


def number(value: float) -> float | None:
    """Round a number for the card and turn NaN into None.

    Args:
        value: the number.

    Returns:
        The value rounded to 4 decimals, or None for NaN.
    """
    return None if np.isnan(value) else round(float(value), 4)


def estimate(value: float, low: float, high: float, wilson: bool = False) -> JsonObject:
    """Write a value with its interval.

    Args:
        value: the value.
        low: the lower bound.
        high: the upper bound.
        wilson: the interval is the Wilson one (``steady_interval``): the estimate says so in ``bound``.

    Returns:
        ``{value, low, high}``, with ``bound: "wilson"`` when ``wilson``.
    """
    found: JsonObject = {"value": number(value), "low": number(low), "high": number(high)}
    return {**found, "bound": WILSON} if wilson else found


def steady_estimate(samples: np.ndarray, value: float, units: int) -> JsonObject:
    """Write a number in [0, 1] with its interval, the Wilson one when the resamples never vary.

    Args:
        samples: ``(resamples,)`` its resampled values.
        value: its value on the images themselves.
        units: the groups it is counted on.

    Returns:
        ``{value, low, high}`` (and ``bound`` for a Wilson interval), as ``estimate``.
    """
    low, high, steady = steady_interval(samples, value, units)
    return estimate(value, float(low), float(high), bool(steady))


def likely_answers(
    likely: np.ndarray, right: np.ndarray, group_index: np.ndarray, weights: np.ndarray
) -> JsonObject:
    """Count the Likely answers and give their share right, with its interval, when there are enough.

    Below ``LIKELY_MIN_ANSWERS`` only the counts are given, as on the coverage curve: a share of 3 answers
    (3 of 3 is 100%) would read as proof against the target.

    Args:
        likely: whether each answer is Likely.
        right: whether each answer is right.
        group_index: the near-duplicate group of each image, resampled whole.
        weights: ``(resamples, groups)`` the bootstrap weights of the groups.

    Returns:
        ``{n, share, right, enough, min_answers, target, accuracy}``: ``accuracy`` is ``{value, low, high}``
        (``bound`` ``wilson`` when the draws never vary) when ``enough``, else None; ``target`` is the share
        right a Likely level is calibrated for.
    """
    total = len(likely)
    count = int(likely.sum())
    hits = int((likely & right).sum())
    enough = count >= LIKELY_MIN_ANSWERS
    found: JsonObject = {
        "n": count,
        "share": number(count / total),
        "right": hits,
        "enough": enough,
        "min_answers": LIKELY_MIN_ANSWERS,
        "target": LIKELY_PRECISION,
        "accuracy": None,
    }
    if enough:
        size = weights.shape[1]
        shown = np.bincount(group_index, weights=likely.astype(np.float64), minlength=size)
        kept = np.bincount(group_index, weights=(likely & right).astype(np.float64), minlength=size)
        with np.errstate(divide="ignore", invalid="ignore"):
            samples = (weights @ kept) / (weights @ shown)
        found["accuracy"] = steady_estimate(samples, hits / count, int((shown > 0).sum()))
    return found


def measure(
    truth: Sequence[str],
    answered: Sequence[str],
    levels: Sequence[str],
    groups: Sequence[str],
    resamples: int = RESAMPLES,
    seed: int = SEED,
    classes: Sequence[str] = (),
) -> JsonObject:
    """Measure the answers of a model against the reference classes.

    Args:
        truth: the reference class of each image.
        answered: the class the model gave to each image.
        levels: the level of each answer (``likely``, ``uncertain``, ``dont_know``).
        groups: the near-duplicate group of each image.
        resamples: bootstrap resamples.
        seed: the seed of the resampling.
        classes: the classes of the model: one with no reference image gets a row at 0, so the headline is
            withheld as for a class under the floor.

    Returns:
        ``{source, status, n, floor, classes, ...}``: ``status`` is ``none`` without any reference image,
        ``not_enough_data`` when a class of the reference or of the model has fewer than ``FLOOR_PER_CLASS``
        images (only the counts are then given) and ``measured`` otherwise, with ``accuracy``, ``macro_f1``
        and ``balanced_accuracy`` (each ``{value, low, high}``), ``likely`` (``likely_answers``),
        ``dont_know`` (how many), ``confusion`` (the ``classes`` of the matrix and its ``counts``: the truth
        in the rows, the answer in the columns), ``groups``, ``resamples`` and ``seed``. ``classes`` lists
        every class of the reference and of the model with ``n``, ``enough`` and, when measured, its
        ``recall``, ``precision`` and ``f1`` with interval.
    """
    count = len(truth)
    names = sorted(set(truth) | set(classes))
    per_class_n = {name: sum(1 for item in truth if item == name) for name in names}
    rows: list[JsonObject] = [
        {"class": name, "n": per_class_n[name], "enough": per_class_n[name] >= FLOOR_PER_CLASS}
        for name in names
    ]
    result: JsonObject = {
        "source": "reference",
        "primary": MACRO_F1,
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
    accuracy, macro, balanced, _ = confusion_metrics(point)
    accuracy_b, macro_b, balanced_b, _ = confusion_metrics(resampled)
    for key, value, samples in (
        ("accuracy", accuracy, accuracy_b),
        ("macro_f1", macro, macro_b),
        ("balanced_accuracy", balanced, balanced_b),
    ):
        result[key] = steady_estimate(samples, float(value), group_count)
    result["confusion"] = {"classes": labels, "counts": point.astype(int).tolist()}
    scores = class_scores(by_group.reshape(group_count, size, size), point, resampled)
    for entry in rows:
        column = position.get(str(entry["class"]))
        if column is not None:
            entry.update({key: found[column] for key, found in scores.items()})
    result["likely"] = likely_answers(
        np.array([level == LIKELY for level in levels]),
        np.array([a == b for a, b in zip(truth, answered, strict=True)]),
        group_index,
        weights,
    )
    result["dont_know"] = {"n": sum(1 for level in levels if level == DONT_KNOW)}
    result.update(groups=group_count, resamples=resamples, seed=seed)
    return result
