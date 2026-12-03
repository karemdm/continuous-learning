"""Threshold, levels and measure of the anomaly type (family ``ano-anomalydino``), NumPy only.

The worker (``workers/anomalydino.py``) gives a score per image: how far its most different patches are
from every patch of the Normal images. This module turns those scores into what the screens show, and
measures them:

- **Threshold ``auto``** (``choose_threshold``): every Normal image is scored against the bank of the other
  Normal images (leave one out, its near-duplicate group left out too); the threshold is the
  ``THRESHOLD_QUANTILE`` (95th) percentile of those scores times ``THRESHOLD_HEADROOM`` (1.1), the rule of
  "Don't know" of classification (``heads.py``). It needs ``MIN_NORMAL`` (5) Normal scores; with fewer
  there is no threshold and every answer is Uncertain. The images kept to measure are never among them.
- **Levels, in words** (``level_of``): with ``m`` the median of the leave-one-out Normal scores and ``t`` the
  threshold, a score below ``m`` is Likely normal, from ``m`` to ``t`` Uncertain normal, from ``t`` to
  ``t + (t - m)`` Uncertain abnormal and above that Likely abnormal. Never a number on screen.
- **Measure** (``measure_auroc``): image AUROC (Normal against every defect class) on the reference, with the
  seeded group bootstrap of ``measure.py`` and a floor of ``FLOOR_PER_SIDE`` (10) images on each side.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from continuous_learning.core.storage import JsonObject
from continuous_learning.ml.heads import LIKELY, UNCERTAIN
from continuous_learning.ml.measure import (
    MEASURED,
    NO_REFERENCE,
    NOT_ENOUGH_DATA,
    RESAMPLES,
    SEED,
    estimate,
    interval,
)

THRESHOLD_QUANTILE = 0.95
THRESHOLD_HEADROOM = 1.1
MIN_NORMAL = 5  # leave-one-out Normal scores a threshold needs
FLOOR_PER_SIDE = 10  # reference images on each side (Normal, defect) below which no AUROC is shown
NORMAL = "normal"  # the side of an answer
ABNORMAL = "abnormal"


@dataclass(frozen=True)
class Threshold:
    """The threshold chosen from the Normal images.

    Attributes:
        value: the threshold, None when there are fewer than ``MIN_NORMAL`` Normal scores.
        median: the median of the Normal scores (None as ``value``).
        normal_images: how many Normal scores it was chosen from.
    """

    value: float | None
    median: float | None
    normal_images: int


def choose_threshold(normal_scores: Sequence[float]) -> Threshold:
    """Choose the threshold ``auto`` from the leave-one-out scores of the Normal images.

    Args:
        normal_scores: the score of each Normal image against the bank of the others.

    Returns:
        The threshold, or one without a value below ``MIN_NORMAL`` scores.
    """
    scores = np.asarray(normal_scores, dtype=np.float64)
    scores = scores[np.isfinite(scores)]
    if scores.size < MIN_NORMAL:
        return Threshold(None, None, int(scores.size))
    value = float(np.quantile(scores, THRESHOLD_QUANTILE)) * THRESHOLD_HEADROOM
    return Threshold(value, float(np.median(scores)), int(scores.size))


def level_of(score: float, threshold: Threshold) -> tuple[str, str]:
    """Give the side and the level of one image score.

    Args:
        score: the image score.
        threshold: the threshold of the version.

    Returns:
        ``(side, level)``: side ``normal`` or ``abnormal``, level ``likely`` or ``uncertain`` (always
        ``uncertain`` without a threshold, where the side is ``normal``).
    """
    if threshold.value is None or threshold.median is None:
        return NORMAL, UNCERTAIN
    band = max(threshold.value - threshold.median, 0.0)
    if score > threshold.value:
        return ABNORMAL, LIKELY if score > threshold.value + band else UNCERTAIN
    return NORMAL, LIKELY if score < threshold.median else UNCERTAIN


def auroc(normal: np.ndarray, abnormal: np.ndarray) -> float:
    """Give the area under the ROC curve of scores where abnormal should be higher (ties count half).

    Args:
        normal: scores of Normal images.
        abnormal: scores of defect images.

    Returns:
        The probability that a defect image scores above a Normal one, NaN when a side is empty.
    """
    if not normal.size or not abnormal.size:
        return float("nan")
    above = (abnormal[:, None] > normal[None, :]).sum() + 0.5 * (abnormal[:, None] == normal[None, :]).sum()
    return float(above / (normal.size * abnormal.size))


def measure_auroc(
    scores: Sequence[float],
    abnormal: Sequence[bool],
    groups: Sequence[str],
    resamples: int = RESAMPLES,
    seed: int = SEED,
) -> JsonObject:
    """Measure the image AUROC on the reference images, with a group-bootstrap interval.

    Args:
        scores: the image score of each reference image.
        abnormal: whether each one is a defect image (any class but Normal).
        groups: the near-duplicate group of each.
        resamples: bootstrap resamples.
        seed: the seed of the resampling.

    Returns:
        ``{source, status, n, normal, abnormal, floor}``: ``status`` is ``none`` without a reference image,
        ``not_enough_data`` below ``FLOOR_PER_SIDE`` images on a side, else ``measured`` with
        ``auroc`` (``{value, low, high}``), ``groups``, ``resamples`` and ``seed``.
    """
    values = np.asarray(scores, dtype=np.float64)
    flags = np.asarray(abnormal, dtype=bool)
    normal_count, abnormal_count = int((~flags).sum()), int(flags.sum())
    result: JsonObject = {
        "source": "reference",
        "n": int(values.size),
        "normal": normal_count,
        "abnormal": abnormal_count,
        "floor": FLOOR_PER_SIDE,
        "status": NO_REFERENCE if not values.size else MEASURED,
    }
    if not values.size:
        return result
    if min(normal_count, abnormal_count) < FLOOR_PER_SIDE:
        result["status"] = NOT_ENOUGH_DATA
        return result
    names, members = np.unique(np.asarray(groups), return_inverse=True)
    rows = [np.flatnonzero(members == index) for index in range(len(names))]
    generator = np.random.default_rng(seed)
    samples = np.full(resamples, np.nan)
    for draw in range(resamples):
        picked = np.concatenate([rows[index] for index in generator.integers(0, len(rows), len(rows))])
        samples[draw] = auroc(values[picked][~flags[picked]], values[picked][flags[picked]])
    low, high = interval(samples)
    result["auroc"] = estimate(auroc(values[~flags], values[flags]), float(low), float(high))
    result["groups"] = len(names)
    result["resamples"] = resamples
    result["seed"] = seed
    return result
