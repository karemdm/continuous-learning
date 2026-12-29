"""The Likely level of a head of several classes per image, chosen for each version.

A suggestion of several classes is right only when its whole set is right. How sure it is is its
**sureness**: for each class, the distance of the probability to the threshold of the class as a share of the
room on that side (below the threshold, a share of the threshold; above it, a share of 1 minus the threshold),
and the smallest of those over the classes. 0 is on the threshold of some class, 1 is every class at 0 or 1. A
share, not a fixed gap, lets a class with a low threshold be clearly absent.

The probabilities of the head are often squeezed together (few examples, many classes), so no fixed sureness
works across versions. The sureness from which a suggestion is Likely is chosen with the rule of one class per
image and of boxes (``heads.likely_cutoff``): the answers are ordered by sureness and a level is kept while
the Wilson lower bound of the share of right sets from it up is at least ``LIKELY_PRECISION``, tested as two
fixed sequences from the top. The answers it is chosen on never saw their thresholds: each image is answered
with the thresholds chosen on the other folds (``multi_head.crossfit_thresholds``), and its sureness is
measured against those.

The images kept to measure are used first. When they are fewer than ``LIKELY_MIN_SUPPORT``, the out-of-fold
answers of the examples are used instead (``source`` ``support``). Fewer than ``LIKELY_MIN_SUPPORT`` there
too: nothing is Likely (``too_few_examples``), as for one class per image. When the answers are enough but no
level reaches the target, nothing is Likely either (``unreachable``).
"""

from dataclasses import dataclass

import numpy as np

from continuous_learning.core.storage import JsonObject
from continuous_learning.ml.embeddings.heads import (
    LIKELY_MIN_SUPPORT,
    LIKELY_OK,
    LIKELY_PRECISION,
    LIKELY_TOO_FEW,
    LIKELY_UNREACHABLE,
    likely_cutoff,
)
from continuous_learning.ml.embeddings.multi_head import crossfit_thresholds

MEASURE = "measure"  # the level was chosen on the images kept to measure
SUPPORT = "support"  # on the out-of-fold answers of the examples
ROOM_FLOOR = 1e-6  # the least room on a side of a threshold (a threshold at 0 or 1)


@dataclass(frozen=True)
class Answered:
    """The answers of some images a Likely level can be chosen on.

    Attributes:
        truth: ``(n, classes)`` booleans: the classes of each image.
        probability: ``(n, classes)``: the probabilities the head gave (out of sample).
        groups: the near-duplicate group of each image.
    """

    truth: np.ndarray
    probability: np.ndarray
    groups: list[str]


def sureness(probability: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """Give how far each image is from the thresholds, as a share of the room on each side.

    Args:
        probability: ``(n, classes)``.
        thresholds: ``(classes,)`` or ``(n, classes)``.

    Returns:
        ``(n,)`` from 0 (on a threshold) to 1 (every class at 0 or 1); 1 without classes.
    """
    if probability.shape[1] == 0:
        return np.ones(probability.shape[0])
    cuts = np.broadcast_to(thresholds, probability.shape)
    above = (probability - cuts) / np.maximum(1.0 - cuts, ROOM_FLOOR)
    below = (cuts - probability) / np.maximum(cuts, ROOM_FLOOR)
    share = np.where(probability >= cuts, above, below)
    return np.asarray(np.clip(share, 0.0, 1.0).min(axis=1))


def likely_cut(sure: np.ndarray, right: np.ndarray) -> float | None:
    """Choose the sureness from which an answer is Likely (``heads.likely_cutoff``).

    Args:
        sure: the sureness of each answer.
        right: whether each answer gave the whole set of classes right.

    Returns:
        The lowest sureness of the sequence that passes; None when none does.
    """
    order = np.argsort(-sure, kind="stable")
    ranked = sure[order]
    end = likely_cutoff(ranked, np.cumsum(right[order]))
    return None if end is None else float(ranked[end])


def choose_likely(
    measured: Answered, support: Answered, fallback: np.ndarray
) -> tuple[float | None, JsonObject]:
    """Choose the Likely level of a version: on the images kept to measure, else on the examples.

    Args:
        measured: the images kept to measure, with their reference classes.
        support: the examples, with their out-of-fold probabilities.
        fallback: the threshold of each class when the other folds cannot choose one.

    Returns:
        The sureness from which a suggestion is Likely (None: nothing is Likely) and what the card keeps:
        ``status`` (``calibrated``, ``unreachable`` or ``too_few_examples``), ``source`` (``measure``,
        ``support`` or None), ``from`` (the sureness), ``target`` (``LIKELY_PRECISION``), ``n`` (the answers
        it was chosen on), ``likely`` (how many of them are Likely) and ``right`` (how many of those are
        right).
    """
    found: JsonObject = {"status": LIKELY_TOO_FEW, "source": None, "from": None, "target": LIKELY_PRECISION}
    pools = ((MEASURE, measured), (SUPPORT, support))
    enough = [(name, pool) for name, pool in pools if len(pool.truth) >= LIKELY_MIN_SUPPORT]
    if not enough:
        return None, {**found, "n": max(len(measured.truth), len(support.truth)), "likely": 0, "right": 0}
    source, pool = enough[0]
    cuts = crossfit_thresholds(pool.truth, pool.probability, pool.groups, fallback)
    sure = sureness(pool.probability, cuts)
    right = ((pool.probability >= cuts) == pool.truth).all(axis=1)
    cut = likely_cut(sure, right)
    likely = sure >= cut if cut is not None else np.zeros(len(sure), dtype=bool)
    found.update(
        status=LIKELY_OK if cut is not None else LIKELY_UNREACHABLE,
        source=source,
        n=len(sure),
        likely=int(likely.sum()),
        right=int((likely & right).sum()),
    )
    found["from"] = None if cut is None else round(cut, 4)
    return cut, found
