"""The coverage curve of a Likely level: how many images are answered Likely, and how many of those are right.

NumPy only, from stored answers (no model runs). Every image kept to measure has a **confidence** (the margin
of a classifier, the image score of the anomaly type: higher means more sure) and whether the answer is
**right**. A candidate Likely level is a cut: an image is answered Likely when its confidence is at least the
cut. For each candidate cut the curve gives:

- ``coverage``: the share of the measured images answered Likely, and ``n``, how many;
- ``accuracy``: the share of those that are right, with its interval (the group bootstrap of ``measure.py``
  and its Wilson fallback, the same ``steady_interval``), only when ``n`` is at least ``LIKELY_MIN_ANSWERS``:
  below it the row says ``enough: false`` and carries no accuracy (never a raw percentage for a tiny ``n``).

The candidates are the distinct confidences that keep at least ``LIKELY_MIN_ANSWERS`` images Likely, at most
``MAX_POINTS`` of them spread evenly, so the curve is a few dozen rows. A lower cut never answers fewer images
as Likely: ``coverage`` never falls along the curve (listed from the highest cut to the lowest). The
**current** level is computed the same way at its own cut, whether or not it is one of the candidates.

**Target.** ``target`` (a share in (0, 1]: "I want 95% right") gives the *lowest* candidate level (the one
that answers the most images Likely) whose accuracy is *surely* at least the target: the lower bound of its
interval, not its point value, reaches it. When no candidate does, ``reachable`` is false.

**Floor.** Below the floor of images kept to measure (decided by the caller, as in ``measure.measure``) the
status is ``not_enough_data``: only the counts are kept, no curve. The resampling is seeded,
so the same answers always give the same curve.
"""

from collections.abc import Sequence

import numpy as np

from continuous_learning.core.storage import JsonObject
from continuous_learning.ml.embeddings.heads import LIKELY_MIN_ANSWERS
from continuous_learning.ml.measure.measure import (
    MEASURED,
    NO_REFERENCE,
    NOT_ENOUGH_DATA,
    RESAMPLES,
    SEED,
    estimate,
    number,
    steady_interval,
)

MAX_POINTS = 40  # candidate levels of a curve, at most
NEVER = float("-inf")  # the confidence of an answer that can never be Likely (Don't know, the normal side)


def candidate_cuts(scores: np.ndarray) -> np.ndarray:
    """Choose the candidate levels: the confidences that keep enough images Likely, spread evenly.

    Args:
        scores: the confidence of each measured image (``NEVER`` for one that is never Likely).

    Returns:
        The cuts from the highest to the lowest, each keeping at least ``LIKELY_MIN_ANSWERS`` images Likely,
        at most ``MAX_POINTS``, always including the lowest one.
    """
    finite = np.unique(scores[np.isfinite(scores)])[::-1]
    kept = np.array([cut for cut in finite if int((scores >= cut).sum()) >= LIKELY_MIN_ANSWERS])
    if kept.size <= MAX_POINTS:
        return kept.astype(np.float64)
    picks = np.unique(np.linspace(0, kept.size - 1, MAX_POINTS).round().astype(int))
    return np.asarray(kept[picks], dtype=np.float64)


def accuracy_rows(
    scores: np.ndarray,
    right: np.ndarray,
    groups: Sequence[str],
    cuts: np.ndarray,
    resamples: int,
    seed: int,
) -> list[JsonObject]:
    """Describe the answers that are Likely at each cut.

    Args:
        scores: the confidence of each measured image.
        right: whether each answer is right.
        groups: the near-duplicate group (or physical part) of each image, resampled whole.
        cuts: the levels to describe.
        resamples: bootstrap resamples.
        seed: the seed of the resampling.

    Returns:
        One row per cut: ``level``, ``n`` (images Likely), ``coverage`` (their share of the measured
        images), ``right`` (how many are right), ``groups`` (the groups they are in), ``enough`` and, when
        enough, ``accuracy`` (``{value, low, high}``, ``bound`` ``wilson`` when the draws never varied).
    """
    total = len(scores)
    _, member = np.unique(np.asarray(groups), return_inverse=True)
    size = int(member.max()) + 1 if total else 0
    shown = np.zeros((size, len(cuts)))
    hits = np.zeros((size, len(cuts)))
    for column, cut in enumerate(cuts):
        likely = scores >= cut
        shown[:, column] = np.bincount(member, weights=likely, minlength=size)
        hits[:, column] = np.bincount(member, weights=likely & right, minlength=size)
    weights = np.random.default_rng(seed).multinomial(size, np.full(size, 1.0 / size), size=resamples)
    with np.errstate(divide="ignore", invalid="ignore"):
        samples = (weights @ hits) / (weights @ shown)
        value = hits.sum(axis=0) / shown.sum(axis=0)
    units = (shown > 0).sum(axis=0)
    low, high, steady = steady_interval(samples, value, units)
    rows: list[JsonObject] = []
    for column, cut in enumerate(cuts):
        count = int(shown[:, column].sum())
        enough = count >= LIKELY_MIN_ANSWERS
        row: JsonObject = {
            "level": round(float(cut), 6),
            "n": count,
            "coverage": number(count / total),
            "right": int(hits[:, column].sum()),
            "groups": int(units[column]),
            "enough": enough,
        }
        if enough:
            row["accuracy"] = estimate(
                float(value[column]), float(low[column]), float(high[column]), bool(steady[column])
            )
        rows.append(row)
    return rows


def lowest_reaching(curve: Sequence[JsonObject], target: float) -> JsonObject:
    """Answer "I want ``target`` right": the lowest level whose accuracy surely reaches it.

    Args:
        curve: the rows of ``accuracy_rows`` from the highest level to the lowest.
        target: the wanted share of right answers, in (0, 1].

    Returns:
        ``{target, reachable, level}``: ``level`` is the row of the lowest candidate level (the most images
        Likely) whose accuracy interval lies wholly at or above the target, or None when no candidate does
        (``reachable`` false).
    """
    found: JsonObject | None = None
    for row in curve:
        accuracy = row.get("accuracy")
        if isinstance(accuracy, dict) and float(accuracy["low"]) >= target:
            found = row
    return {"target": target, "reachable": found is not None, "level": found}


def coverage_curve(
    scores: Sequence[float],
    right: Sequence[bool],
    groups: Sequence[str],
    enough: bool,
    current: float | None,
    target: float | None = None,
    resamples: int = RESAMPLES,
    seed: int = SEED,
) -> JsonObject:
    """Compute the coverage curve of the measured images of a version.

    Args:
        scores: the confidence of each measured image; use ``NEVER`` for an answer that is never Likely.
        right: whether the answer of each image is right.
        groups: the group of each image, resampled whole.
        enough: whether the measured images reach the floor (the caller's rule, as ``measure.measure``).
        current: the cut of the level the version has now (None when no answer is Likely at all).
        target: the share of right answers wanted, in (0, 1], or None.
        resamples: bootstrap resamples.
        seed: the seed of the resampling.

    Returns:
        ``{source, status, n, min_answers}``: ``status`` is ``none`` without a measured image and
        ``not_enough_data`` below the floor (nothing more is given); else ``measured`` with ``curve`` (rows of
        ``accuracy_rows``, highest level first), ``current`` (a row; ``level`` None and ``n`` 0 when nothing
        is Likely), ``resamples``, ``seed`` and, with a target, ``target`` (``lowest_reaching``).
    """
    result: JsonObject = {
        "source": "reference",
        "n": len(scores),
        "min_answers": LIKELY_MIN_ANSWERS,
        "status": NO_REFERENCE if not len(scores) else MEASURED,
    }
    if not len(scores):
        return result
    if not enough:
        result["status"] = NOT_ENOUGH_DATA
        return result
    values = np.asarray(scores, dtype=np.float64)
    values = np.where(np.isnan(values), NEVER, values)
    flags = np.asarray(right, dtype=bool)
    cuts = candidate_cuts(values)
    at_current = np.array([np.inf if current is None else current])
    rows = accuracy_rows(values, flags, groups, np.concatenate([cuts, at_current]), resamples, seed)
    result["curve"] = rows[:-1]
    result["current"] = {**rows[-1], "level": current}
    result.update(resamples=resamples, seed=seed)
    if target is not None:
        result["target"] = lowest_reaching(rows[:-1], target)
    return result
