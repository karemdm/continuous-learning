"""Threshold, levels and measure of the anomaly type (family ``ano-anomalydino``), NumPy only.

The worker (``workers/anomalydino.py``) gives a score per image: how far its most different patches are
from every patch of the Normal images. This module turns those scores into what the screens show, and
measures them:

- **Threshold ``auto``** (``choose_threshold``): every Normal image is scored against the bank of the other
  Normal images (leave one out, its near-duplicate group left out too); the threshold is the
  ``THRESHOLD_QUANTILE`` (95th) percentile of those scores times ``THRESHOLD_HEADROOM`` (1.1), the rule of
  "Don't know" of classification (``heads.py``). It needs ``MIN_NORMAL`` (5) Normal scores; with fewer
  there is no threshold and every answer is Uncertain. The images kept to measure are never among them.
- **Levels, in words** (``calibrate_levels``, ``level_of``): the threshold decides the side (normal or
  abnormal); the level follows the rule of classification (``heads.margin_calibration``) and boxes
  (``box_levels.score_calibration``) on the out-of-sample answers, which come for free: the leave-one-out
  scores of the Normal images and the scores of the images labelled with a defect class (never in the bank).
  **Likely abnormal** from the lowest score above the threshold from which the answers are at least
  ``LIKELY_MIN_ANSWERS`` and the Wilson lower bound (``LIKELY_Z``) of their share of defect images is at least
  ``LIKELY_PRECISION``; **Likely normal** up to the highest score at or below the threshold from which down
  the same holds for the share of Normal images. Without such a score every answer on that side is Uncertain
  and ``missing_defect_images`` or ``missing_normal_images`` says about how many more labelled images would be
  enough (a hint, as ``box_levels.missing_images``); with no defect image labelled nothing is Likely abnormal.
  Never a number on screen.
- **Score map** (``map_values``): one fixed scale per version, 0 at the median Normal score ``m`` and 1 at
  ``t + (t - m)``, clipped, so the same colour means the same on every image.
- **Measure** (``measure_auroc``): image AUROC (Normal against every defect class) on the reference, with the
  seeded group bootstrap of ``measure.py`` and a floor of ``FLOOR_PER_SIDE`` (10) images on each side.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from continuous_learning.core.storage import JsonObject
from continuous_learning.ml.box_levels import OUTLOOK_MAX_IMAGES, score_calibration
from continuous_learning.ml.heads import (
    LIKELY,
    LIKELY_MIN_ANSWERS,
    LIKELY_OK,
    LIKELY_PRECISION,
    UNCERTAIN,
    wilson_lower,
)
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
NO_THRESHOLD = "no_threshold"  # status of both sides below ``MIN_NORMAL`` Normal scores
NO_DEFECT = "no_defect_images"  # status of the abnormal side with no image labelled with a defect class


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


@dataclass(frozen=True)
class Levels:
    """The threshold and the calibrated levels of a version.

    Attributes:
        threshold: the threshold ``auto``.
        likely_abnormal: the score from which an answer is Likely abnormal (infinity when none is).
        likely_normal: the score up to which an answer is Likely normal (minus infinity when none is).
        abnormal: what the calibration of the abnormal side found (``status``, ``answers``, ``precision``).
        normal: the same for the normal side.
        missing_defect_images: about how many more defect images would let some answer be Likely abnormal.
        missing_normal_images: the same in Normal images for Likely normal (or for a threshold at all).
    """

    threshold: Threshold
    likely_abnormal: float
    likely_normal: float
    abnormal: JsonObject
    normal: JsonObject
    missing_defect_images: int | None
    missing_normal_images: int | None

    def to_json(self) -> JsonObject:
        """Give the levels as a version card can store them (cut points null when no answer is Likely).

        Returns:
            ``{threshold, median, normal_images, likely_abnormal, likely_normal, abnormal, normal,
            missing_images: {defect, normal}}``.
        """
        return {
            "threshold": self.threshold.value,
            "median": self.threshold.median,
            "normal_images": self.threshold.normal_images,
            "likely_abnormal": self.likely_abnormal if np.isfinite(self.likely_abnormal) else None,
            "likely_normal": self.likely_normal if np.isfinite(self.likely_normal) else None,
            "abnormal": self.abnormal,
            "normal": self.normal,
            "missing_images": {"defect": self.missing_defect_images, "normal": self.missing_normal_images},
        }


def _finite(scores: Sequence[float]) -> np.ndarray:
    """Keep the finite scores.

    Args:
        scores: image scores.

    Returns:
        The finite ones, as float64.
    """
    values = np.asarray(scores, dtype=np.float64)
    return values[np.isfinite(values)]


def missing_answers(hits: np.ndarray, others: np.ndarray, total: int) -> int | None:
    """Say about how many more images of one side would let a cut on it reach the rule of Likely.

    Only a hint for the screen, never part of the rule. Each cut keeps ``hits`` of the ``total`` images of the
    side and ``others`` images of the other side beyond it; the new images land beyond each cut in the share
    measured so far (``hits / total``) while the others stay as they are, the most favourable case of the cut,
    so the screen says "at least about". With no image of the side yet (``total`` 0) the new images are taken
    beyond every answer. The smallest number over the cuts wins.

    Args:
        hits: per cut, the images of the side beyond it.
        others: per cut, the images of the other side beyond it.
        total: the images of the side in all.

    Returns:
        The images to add (at least 1); None when no number up to ``OUTLOOK_MAX_IMAGES`` is enough.
    """
    more = np.arange(1, OUTLOOK_MAX_IMAGES + 1, dtype=np.float64)[:, None]
    if total > 0:
        kept = hits.astype(np.float64)[None, :] * (total + more) / total
        rest = others.astype(np.float64)[None, :]
    else:
        kept, rest = more, np.zeros((1, 1))
    count = kept + rest
    enough = count >= LIKELY_MIN_ANSWERS
    bound = wilson_lower(np.where(enough, kept, 0.0), np.where(enough, count, 1.0))
    rows = np.flatnonzero((enough & (bound >= LIKELY_PRECISION)).any(axis=1))
    return int(more[rows[0], 0]) if len(rows) else None


def _side(scores: np.ndarray, right: np.ndarray, total: int) -> tuple[float, JsonObject, int | None]:
    """Calibrate one side, its answers ranked from the most typical of it (the largest score).

    Args:
        scores: the answers on the side, larger meaning more typical of the side.
        right: 1 for an image of the side, 0 for one of the other.
        total: the images of the side in all (on both sides of the threshold).

    Returns:
        The cut (infinity when no answer is Likely), what ``box_levels.score_calibration`` found and, without
        a cut, the hint of ``missing_answers``.
    """
    cut, found = score_calibration(scores, right)
    if found["status"] == LIKELY_OK:
        return cut, found, None
    order = np.argsort(-scores, kind="stable")
    ranked = scores[order]
    ends = np.flatnonzero(np.append(ranked[1:] < ranked[:-1], True)) if ranked.size else np.zeros(0, np.int64)
    hits = np.cumsum(right[order])[ends]
    return cut, found, missing_answers(hits, ends + 1 - hits, total)


def calibrate_levels(normal_scores: Sequence[float], defect_scores: Sequence[float]) -> Levels:
    """Choose the threshold and calibrate both levels on the out-of-sample answers.

    Args:
        normal_scores: the leave-one-out score of each Normal image (never one kept to measure).
        defect_scores: the score of each image labelled with a defect class (never one kept to measure).

    Returns:
        The levels. Below ``MIN_NORMAL`` Normal scores both sides are ``no_threshold`` and
        ``missing_normal_images`` is what is left to ``MIN_NORMAL``; with no defect score the abnormal side
        is ``no_defect_images``.
    """
    normal, defect = _finite(normal_scores), _finite(defect_scores)
    threshold = choose_threshold(normal.tolist())
    if threshold.value is None:
        empty: JsonObject = {"status": NO_THRESHOLD, "answers": 0, "precision": None}
        missing = MIN_NORMAL - threshold.normal_images
        return Levels(threshold, float("inf"), float("-inf"), empty, dict(empty), None, missing)
    scores = np.concatenate([normal, defect])
    is_defect = np.concatenate([np.zeros(normal.size, np.int64), np.ones(defect.size, np.int64)])
    above = scores > threshold.value
    if defect.size:
        likely_abnormal, abnormal, missing_defect = _side(scores[above], is_defect[above], int(defect.size))
    else:
        likely_abnormal, missing_defect = float("inf"), missing_answers(np.zeros(0), np.zeros(0), 0)
        abnormal = {"status": NO_DEFECT, "answers": int(above.sum()), "precision": None}
    low, normal_found, missing_normal = _side(-scores[~above], 1 - is_defect[~above], int(normal.size))
    return Levels(threshold, likely_abnormal, -low, abnormal, normal_found, missing_defect, missing_normal)


def level_of(score: float, levels: Levels) -> tuple[str, str]:
    """Give the side and the level of one image score.

    Args:
        score: the image score.
        levels: the levels of the version.

    Returns:
        ``(side, level)``: side ``abnormal`` above the threshold, else ``normal``; level ``likely`` from the
        cut of its side, else ``uncertain`` (always ``uncertain`` on the normal side without a threshold).
    """
    value = levels.threshold.value
    if value is None:
        return NORMAL, UNCERTAIN
    if score > value:
        return ABNORMAL, LIKELY if score >= levels.likely_abnormal else UNCERTAIN
    return NORMAL, LIKELY if score <= levels.likely_normal else UNCERTAIN


def map_values(scores: np.ndarray, threshold: Threshold) -> np.ndarray:
    """Put patch scores on the fixed scale of the version's score map.

    Args:
        scores: patch scores, any shape.
        threshold: the threshold of the version.

    Returns:
        The values from 0 (the median Normal score ``m``) to 1 (``t + (t - m)``), clipped; zeros without a
        threshold, and 0 or 1 on either side of the median when the threshold is not above it.
    """
    values = np.asarray(scores, dtype=np.float64)
    if threshold.value is None or threshold.median is None:
        return np.zeros_like(values)
    span = 2.0 * (threshold.value - threshold.median)
    if span <= 0:
        return (values > threshold.median).astype(np.float64)
    return np.clip((values - threshold.median) / span, 0.0, 1.0)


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
