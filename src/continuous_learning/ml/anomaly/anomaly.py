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
  scores of the Normal images, the scores of the images labelled with a defect class and those of the images
  kept to measure, with their reference class (none of them is in the bank). The images kept to measure count
  because a folder imported with its classes keeps most of its images to measure, every defect image among
  them, so the examples alone could never make an answer Likely; as for several classes per image
  (``multi_levels.py``), the share of right Likely answers that Evaluate then shows on them is partly measured
  on the images the levels were chosen on. The threshold ``auto`` stays on the Normal examples alone.
  **Likely abnormal** from the lowest score above the threshold from which the answers are at least
  ``LIKELY_MIN_ANSWERS`` and the Wilson lower bound (``LIKELY_Z``) of their share of defect images is at least
  ``LIKELY_PRECISION``, and the same share at the mix of images expected in use (``expected_precision``,
  weighted by ``expected_defect_share`` of the images to predict) is at least ``LIKELY_PRECISION`` too;
  **Likely normal** up to the highest score at or below the threshold from which down
  the same holds for the share of Normal images. Without such a score every answer on that side is Uncertain
  and ``missing_defect_images`` or ``missing_normal_images`` says about how many more labelled images would be
  enough (a hint, as ``box_levels.missing_images``); with no defect image labelled nothing is Likely abnormal.
  The level is shown with the score on the scale of the map beside it, never a percentage.
- **Score map** (``map_values``): one fixed scale per version, 0 at the median Normal score ``m`` and 1 at
  ``t + (t - m)``, clipped, so the same colour means the same on every image.
- **Measure** (``measure_auroc``): image AUROC (Normal against every defect class) on the reference, with the
  seeded group bootstrap of ``measure.py`` and a floor of ``FLOOR_PER_SIDE`` (10) images on each side. The
  AUROC is read from the ranks of the scores (one sort per resample), and a measure is kept by its inputs
  (``MEASURED_KEPT`` of them): the same scores, sides, parts and seed give the same answer, so Evaluate
  opening the same version again does not resample it again.
"""

import copy
import hashlib
import threading
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np

from continuous_learning.core.storage import JsonObject
from continuous_learning.labeling.classes.review import LIKELY, UNCERTAIN
from continuous_learning.ml.detection.box_levels import OUTLOOK_MAX_IMAGES
from continuous_learning.ml.embeddings.heads import (
    LIKELY_MIN_ANSWERS,
    LIKELY_OK,
    LIKELY_PRECISION,
    LIKELY_TOO_FEW,
    LIKELY_UNREACHABLE,
    wilson_lower,
)
from continuous_learning.ml.measure.measure import (
    MEASURED,
    NO_REFERENCE,
    NOT_ENOUGH_DATA,
    RESAMPLES,
    SEED,
    steady_estimate,
)
from continuous_learning.ml.measure.primary import AUROC

THRESHOLD_QUANTILE = 0.95
THRESHOLD_HEADROOM = 1.1
MIN_NORMAL = 5  # leave-one-out Normal scores a threshold needs
FLOOR_PER_SIDE = 10  # reference images on each side (Normal, defect) below which no AUROC is shown
NORMAL = "normal"  # the side of an answer
ABNORMAL = "abnormal"
NO_THRESHOLD = "no_threshold"  # status of both sides below ``MIN_NORMAL`` Normal scores
NO_DEFECT = "no_defect_images"  # status of the abnormal side with no image labelled with a defect class
MIN_PREDICTED = 10  # images to predict below which the expected share of defects is the labelled one
PREDICTED = "predicted"  # the expected share of defect images was estimated on the images to predict
LABELLED = "labelled"  # it is the share among the labelled images
MIN_SEPARATION = 0.1  # least gap of the shares above the threshold (defect minus Normal) to estimate it
SEPARATION_MIN_LABELS = 3  # labelled images on each side below which it is not said whether they separate
OVERLAP_AUROC = 0.7  # the AUROC of the labelled scores under which Normal and defect images overlap
TOO_FEW_LABELS = "too_few_labels"  # status of ``separation``
OVERLAP = "overlap"
SEPARATED = "separated"
MEASURED_KEPT = 128  # measures kept by their inputs (``measure_auroc``)

_measured: OrderedDict[bytes, JsonObject] = OrderedDict()
_measured_lock = threading.Lock()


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
        defect_share: the expected share of defect images the levels were weighted by (None without a
            threshold).
        share_from: where that share comes from: ``predicted`` (estimated on the images to predict) or
            ``labelled`` (the labelled images); None without a threshold.
        separation: how far apart the Normal and the defect examples score (``separation``).
        measured: how many images kept to measure the levels were calibrated on, with the examples.
    """

    threshold: Threshold
    likely_abnormal: float
    likely_normal: float
    abnormal: JsonObject
    normal: JsonObject
    missing_defect_images: int | None
    missing_normal_images: int | None
    defect_share: float | None = None
    share_from: str | None = None
    separation: JsonObject | None = None
    measured: int = 0

    def to_json(self) -> JsonObject:
        """Give the levels as a version card can store them (cut points null when no answer is Likely).

        Returns:
            ``{threshold, median, normal_images, likely_abnormal, likely_normal, abnormal, normal,
            missing_images: {defect, normal}, defect_share: {value, from}, separation, measured}``.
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
            "defect_share": {
                "value": None if self.defect_share is None else round(self.defect_share, 4),
                "from": self.share_from,
            },
            "separation": self.separation,
            "measured": self.measured,
        }

    @classmethod
    def from_json(cls, data: JsonObject) -> "Levels":
        """Read the levels a version card stored (``to_json``), so the version answers new images with them.

        Args:
            data: ``levels`` of the card.

        Returns:
            The levels; a null cut point means no answer of that side is Likely.
        """
        missing: JsonObject = data.get("missing_images") or {}
        share: JsonObject = data.get("defect_share") or {}
        likely_abnormal, likely_normal = data.get("likely_abnormal"), data.get("likely_normal")
        return cls(
            Threshold(data.get("threshold"), data.get("median"), int(data.get("normal_images") or 0)),
            float("inf") if likely_abnormal is None else float(likely_abnormal),
            float("-inf") if likely_normal is None else float(likely_normal),
            data.get("abnormal") or {},
            data.get("normal") or {},
            missing.get("defect"),
            missing.get("normal"),
            share.get("value"),
            share.get("from"),
            data.get("separation"),
            int(data.get("measured") or 0),
        )


def _finite(scores: Sequence[float]) -> np.ndarray:
    """Keep the finite scores.

    Args:
        scores: image scores.

    Returns:
        The finite ones, as float64.
    """
    values = np.asarray(scores, dtype=np.float64)
    return values[np.isfinite(values)]


def missing_answers(
    hits: np.ndarray, others: np.ndarray, total: int, other_total: int, share: float | None
) -> int | None:
    """Say about how many more images of one side would let a cut on it reach the rule of Likely.

    Only a hint for the screen, never part of the rule. Each cut keeps ``hits`` of the ``total`` images of the
    side and ``others`` images of the other side beyond it; the new images land beyond each cut in the share
    measured so far (``hits / total``) while the others stay as they are, the most favourable case of the cut,
    so the screen says "at least about". With no image of the side yet (``total`` 0) the new images are taken
    beyond every answer. The smallest number over the cuts wins; each is checked with the rule of ``_side``.

    Args:
        hits: per cut, the images of the side beyond it.
        others: per cut, the images of the other side beyond it.
        total: the images of the side in all.
        other_total: the images of the other side in all.
        share: the expected share of the side's images among the images to predict; None for the share of
            the labelled images once the new ones are added.

    Returns:
        The images to add (at least 1); None when no number up to ``OUTLOOK_MAX_IMAGES`` is enough.
    """
    more = np.arange(1, OUTLOOK_MAX_IMAGES + 1, dtype=np.float64)[:, None]
    if total > 0:
        kept = hits.astype(np.float64)[None, :] * (total + more) / total
        rest = np.broadcast_to(others.astype(np.float64)[None, :], kept.shape)
    else:
        kept, rest = more, np.zeros(more.shape)
    count = kept + rest
    expected = (total + more) / (total + more + other_total) if share is None else np.full(more.shape, share)
    bound = np.minimum(
        expected_precision(kept, rest, expected, total + more, other_total),
        wilson_lower(kept, np.maximum(count, 1.0)),
    )
    rows = np.flatnonzero(((count >= LIKELY_MIN_ANSWERS) & (bound >= LIKELY_PRECISION)).any(axis=1))
    return int(more[rows[0], 0]) if len(rows) else None


def expected_defect_share(
    normal: np.ndarray, defect: np.ndarray, predicted: np.ndarray, threshold: float
) -> float | None:
    """Estimate the share of defect images among the images to predict.

    The share above the threshold of the images to predict mixes the share of defect images found there
    (``found``, from the labelled defect images) and of Normal images flagged there (``false``, from the
    leave-one-out Normal scores); solving the mix gives the share of defect images (adjusted count). With
    fewer than ``MIN_PREDICTED`` images to predict, no defect image or the two shares closer than
    ``MIN_SEPARATION`` there is no estimate (the levels then use the share of the labelled images).

    Args:
        normal: the leave-one-out Normal scores.
        defect: the scores of the images labelled with a defect class.
        predicted: the scores of the images to predict.
        threshold: the threshold.

    Returns:
        The expected share of defect images, from 0 to 1; None without an estimate.
    """
    if predicted.size < MIN_PREDICTED or not defect.size or not normal.size:
        return None
    found, false = float(np.mean(defect > threshold)), float(np.mean(normal > threshold))
    if found - false < MIN_SEPARATION:
        return None
    return float(np.clip((float(np.mean(predicted > threshold)) - false) / (found - false), 0.0, 1.0))


def expected_precision(
    hits: np.ndarray,
    wrong: np.ndarray,
    share: float | np.ndarray,
    side_total: int | np.ndarray,
    other_total: int,
) -> np.ndarray:
    """Give a lower bound of the share of right answers beyond each cut, at the expected mix of images.

    The answers beyond a cut are right in the share of the side's images found there and wrong in the share
    of the other side's images there, each weighted by its expected share among the images to predict
    (``share`` and ``1 - share``), not by the mix of the labelled images. Both shares are taken at their
    Wilson bound (``LIKELY_Z``), the lower one for the side and the upper one for the other side, so a cut
    with no wrong answer out of few images of the other side is not taken as perfect.

    Args:
        hits: per cut, the images of the side beyond it.
        wrong: per cut, the images of the other side beyond it.
        share: the expected share of the side's images among the images to predict (or one per row).
        side_total: the images of the side in all (or one per row).
        other_total: the images of the other side in all (0: its share beyond any cut is taken as 1).

    Returns:
        The bound per cut.
    """
    sides = np.broadcast_to(np.maximum(np.asarray(side_total, np.float64), 1.0), hits.shape)
    found = wilson_lower(hits.astype(np.float64), sides)
    if other_total:
        kept = np.full(wrong.shape, float(other_total))
        false = 1.0 - wilson_lower(kept - wrong.astype(np.float64), kept)
    else:
        false = np.ones(wrong.shape)
    right = share * found
    total = right + (1.0 - share) * false
    return np.asarray(np.where(total > 0, right / np.where(total > 0, total, 1.0), 0.0))


def _side(
    scores: np.ndarray, right: np.ndarray, total: int, other_total: int, share: float | None
) -> tuple[float, JsonObject, int | None]:
    """Calibrate one side, its answers ranked from the most typical of it (the largest score).

    The cut is the lowest score from which the answers beyond it are at least ``LIKELY_MIN_ANSWERS`` and both
    the Wilson lower bound of their share of right answers (the rule of classification and boxes) and the
    bound of ``expected_precision`` (the same at the mix expected among the images to predict) are at least
    ``LIKELY_PRECISION``.

    Args:
        scores: the answers on the side, larger meaning more typical of the side.
        right: 1 for an image of the side, 0 for one of the other.
        total: the images of the side in all (on both sides of the threshold).
        other_total: the images of the other side in all.
        share: the expected share of the side's images among the images to predict; None for their share
            among the labelled images.

    Returns:
        The cut (infinity when no answer is Likely), what the calibration found (``status``, ``answers``,
        ``precision`` of the labelled answers beyond the cut and its ``expected`` bound) and, without a cut,
        the hint of ``missing_answers``.
    """
    order = np.argsort(-scores, kind="stable")
    ranked = scores[order]
    count = np.arange(1, len(scores) + 1)
    hits = np.cumsum(right[order])
    ends = np.append(ranked[1:] < ranked[:-1], True) if ranked.size else np.zeros(0, dtype=bool)
    found: JsonObject = {"status": LIKELY_TOO_FEW, "answers": int(len(scores)), "precision": None}
    if len(scores) >= LIKELY_MIN_ANSWERS:
        weight = total / (total + other_total) if share is None else share
        bound = expected_precision(hits, count - hits, weight, total, other_total)
        plain = wilson_lower(hits.astype(np.float64), count.astype(np.float64))
        valid = np.flatnonzero(
            ends & (count >= LIKELY_MIN_ANSWERS) & (plain >= LIKELY_PRECISION) & (bound >= LIKELY_PRECISION)
        )
        if len(valid):
            last = int(valid[-1])
            return (
                float(ranked[last]),
                {
                    "status": LIKELY_OK,
                    "answers": int(count[last]),
                    "precision": round(float(hits[last] / count[last]), 4),
                    "expected": round(float(bound[last]), 4),
                },
                None,
            )
        found = {"status": LIKELY_UNREACHABLE, "answers": 0, "precision": None}
    at = np.flatnonzero(ends)
    return float("inf"), found, missing_answers(hits[at], at + 1 - hits[at], total, other_total, share)


def measured_sides(
    measured: tuple[Mapping[str, float], Mapping[str, str]], normal: str
) -> tuple[list[float], list[float]]:
    """Split the scores of the images kept to measure by the side of their reference class.

    Args:
        measured: the score of each measured image and the reference class of each image kept to measure.
        normal: the id of the Normal class.

    Returns:
        The scores of the measured images whose reference is Normal, then of those with a defect class.
    """
    scores, reference = measured
    normal_side = [score for image_id, score in scores.items() if reference.get(image_id) == normal]
    defect_side = [
        score for image_id, score in scores.items() if reference.get(image_id) not in (None, normal)
    ]
    return normal_side, defect_side


def calibrate_levels(
    normal_scores: Sequence[float],
    defect_scores: Sequence[float],
    predicted_scores: Sequence[float] = (),
    chosen: float | None = None,
    measured: tuple[Sequence[float], Sequence[float]] = ((), ()),
) -> Levels:
    """Choose the threshold and calibrate both levels on the out-of-sample answers.

    Args:
        normal_scores: the leave-one-out score of each Normal image (never one kept to measure); they alone
            set the threshold ``auto``.
        defect_scores: the score of each image labelled with a defect class (never one kept to measure).
        predicted_scores: the scores of the images to predict, only to estimate their share of defect images
            (``expected_defect_share``).
        chosen: a threshold that replaces the one ``auto`` (``threshold_choice.threshold_used``); it still
            needs ``MIN_NORMAL`` Normal scores.
        measured: the scores of the images kept to measure whose reference is Normal, then of those whose
            reference is a defect class; they join the examples of their side for the levels.

    Returns:
        The levels. Below ``MIN_NORMAL`` Normal scores both sides are ``no_threshold`` and
        ``missing_normal_images`` is what is left to ``MIN_NORMAL``; with no defect score the abnormal side
        is ``no_defect_images``.
    """
    normal, defect = _finite(normal_scores), _finite(defect_scores)
    threshold = choose_threshold(normal.tolist())
    if threshold.value is not None and chosen is not None:
        threshold = replace(threshold, value=float(chosen))
    apart = separation(normal, defect)
    if threshold.value is None:
        empty: JsonObject = {"status": NO_THRESHOLD, "answers": 0, "precision": None}
        missing = MIN_NORMAL - threshold.normal_images
        return Levels(
            threshold, float("inf"), float("-inf"), empty, dict(empty), None, missing, separation=apart
        )
    kept = int(len(measured[0]) + len(measured[1]))
    normal = np.concatenate([normal, _finite(measured[0])])
    defect = np.concatenate([defect, _finite(measured[1])])
    share = expected_defect_share(normal, defect, _finite(predicted_scores), threshold.value)
    normal_share = None if share is None else 1.0 - share
    scores = np.concatenate([normal, defect])
    is_defect = np.concatenate([np.zeros(normal.size, np.int64), np.ones(defect.size, np.int64)])
    above = scores > threshold.value
    if defect.size:
        likely_abnormal, abnormal, missing_defect = _side(
            scores[above], is_defect[above], int(defect.size), int(normal.size), share
        )
    else:
        likely_abnormal = float("inf")
        missing_defect = missing_answers(np.zeros(0), np.zeros(0), 0, int(normal.size), None)
        abnormal = {"status": NO_DEFECT, "answers": int(above.sum()), "precision": None}
    low, normal_found, missing_normal = _side(
        -scores[~above], 1 - is_defect[~above], int(normal.size), int(defect.size), normal_share
    )
    weighted = defect.size / (normal.size + defect.size) if share is None else share
    return Levels(
        threshold,
        likely_abnormal,
        -low,
        abnormal,
        normal_found,
        missing_defect,
        missing_normal,
        float(weighted),
        PREDICTED if share is not None else LABELLED,
        apart,
        kept,
    )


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


def separation(normal: np.ndarray, defect: np.ndarray) -> JsonObject:
    """Say whether the scores of the labelled Normal and defect images tell them apart.

    Args:
        normal: the leave-one-out scores of the labelled Normal images.
        defect: the scores of the images labelled with a defect class.

    Returns:
        ``{status, auroc}``: ``status`` is ``too_few_labels`` when a side has fewer than
        ``SEPARATION_MIN_LABELS`` images, ``overlap`` when the AUROC is under ``OVERLAP_AUROC`` (these
        defects are not told apart yet) and ``separated`` otherwise; ``auroc`` is null for the first.
    """
    if min(normal.size, defect.size) < SEPARATION_MIN_LABELS:
        return {"status": TOO_FEW_LABELS, "auroc": None}
    value = auroc(normal, defect)
    return {"status": OVERLAP if value < OVERLAP_AUROC else SEPARATED, "auroc": round(value, 3)}


def auroc(normal: np.ndarray, abnormal: np.ndarray) -> float:
    """Give the area under the ROC curve of scores where abnormal should be higher (ties count half).

    The count of the pairs a defect image wins is read from the ranks of the scores (average ranks for ties),
    one sort instead of every pair compared; a NaN score wins and ties no pair, as compared pair by pair.

    Args:
        normal: scores of Normal images.
        abnormal: scores of defect images.

    Returns:
        The probability that a defect image scores above a Normal one, NaN when a side is empty.
    """
    if not normal.size or not abnormal.size:
        return float("nan")
    kept_abnormal = abnormal[~np.isnan(abnormal)]
    joined = np.concatenate([kept_abnormal, normal[~np.isnan(normal)]])
    _, positions, counts = np.unique(joined, return_inverse=True, return_counts=True)
    average_ranks = np.cumsum(counts) - (counts - 1) / 2.0
    rank_sum = average_ranks[positions[: kept_abnormal.size]].sum()
    above = rank_sum - kept_abnormal.size * (kept_abnormal.size + 1) / 2.0
    return float(above / (normal.size * abnormal.size))


def measure_key(
    values: np.ndarray, flags: np.ndarray, groups: Sequence[str], resamples: int, seed: int
) -> bytes:
    """Give the key a measure is kept by: a digest of everything it is computed from.

    Args:
        values: the image scores.
        flags: whether each image is a defect image.
        groups: the physical part of each image.
        resamples: bootstrap resamples.
        seed: the seed of the resampling.

    Returns:
        The SHA-256 digest of the inputs.
    """
    digest = hashlib.sha256(f"{values.size}:{resamples}:{seed}:".encode())
    digest.update(values.tobytes())
    digest.update(flags.tobytes())
    digest.update("\0".join(str(group) for group in groups).encode())
    return digest.digest()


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
        groups: the physical part of each (``ml/anomaly/learn.part_groups``).
        resamples: bootstrap resamples.
        seed: the seed of the resampling.

    Returns:
        ``{source, status, n, normal, abnormal, floor}``: ``status`` is ``none`` without a reference image,
        ``not_enough_data`` below ``FLOOR_PER_SIDE`` images on a side, else ``measured`` with
        ``auroc`` (``{value, low, high}``), ``groups``, ``resamples`` and ``seed``. A copy of the answer kept
        for the same inputs when there is one.
    """
    values = np.asarray(scores, dtype=np.float64)
    flags = np.asarray(abnormal, dtype=bool)
    key = measure_key(values, flags, groups, resamples, seed)
    with _measured_lock:
        kept = _measured.get(key)
        if kept is not None:
            _measured.move_to_end(key)
            return copy.deepcopy(kept)
    result = bootstrap_auroc(values, flags, groups, resamples, seed)
    with _measured_lock:
        _measured[key] = copy.deepcopy(result)
        while len(_measured) > MEASURED_KEPT:
            _measured.popitem(last=False)
    return result


def bootstrap_auroc(
    values: np.ndarray, flags: np.ndarray, groups: Sequence[str], resamples: int, seed: int
) -> JsonObject:
    """Measure the image AUROC with its group-bootstrap interval, without the kept measures.

    Args:
        values: the image score of each reference image.
        flags: whether each one is a defect image.
        groups: the physical part of each.
        resamples: bootstrap resamples.
        seed: the seed of the resampling.

    Returns:
        The answer of ``measure_auroc``.
    """
    normal_count, abnormal_count = int((~flags).sum()), int(flags.sum())
    result: JsonObject = {
        "source": "reference",
        "primary": AUROC,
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
    # a perfect separation gives 1 in every draw: then the Wilson bound on the groups of the smaller side
    sides = [len(np.unique(members[flags == side])) for side in (False, True)]
    result["auroc"] = steady_estimate(samples, auroc(values[~flags], values[flags]), min(sides))
    result["groups"] = len(names)
    result["resamples"] = resamples
    result["seed"] = seed
    return result
