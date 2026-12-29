"""The heads of the example-based classifier (family ``cls-memory-dinov2``): prototype, ridge and k-NN.

NumPy only: the head runs in the server, never in the ML Python, so the core never imports torch. The input
is the L2-normalised embedding of each image (``ml/embeddings/embeddings.py``), so the dot product of two
vectors is their cosine.

Heads (every one gives a score per class; the largest is the answer):

- **prototype**: the cosine to the mean of each class (the mean is normalised again). Works from one example
  per class.
- **ridge**: ridge regression to the one-hot classes, closed form in float64, solved with a Cholesky
  factorisation (the dual form ``(K + lambda I) a = Y`` when there are fewer examples than dimensions, else
  the primal one), with an unpenalised intercept. ``lambda`` is chosen from ``LAMBDAS`` by leave-one-out: the
  leave-one-out residuals of a ridge are exact in closed form (``(I - H_gg)^-1 e_g`` for a left-out group,
  ``e_i / (1 - H_ii)`` for one image), so no refit is needed (``head_fit.py``).
- **k-NN**: the k most similar examples vote, each with the weight ``max(cosine, 0)``; the score of a class is
  its share of the votes. ``k = min(5, smallest class - 1)``, at least 1.

Automatic choice (``HEAD_AUTO``): **ridge, always**, unless every class has at least ``COMPARE_FROM`` (10)
examples: only then the head with the best leave-one-out accuracy on the support wins (a tie goes to the
simpler one: prototype, ridge, k-NN). With fewer examples the comparison is noise (on a texture dataset the
automatic choice lost accuracy against plain ridge at 5 examples per class), and ridge was the best or tied
head everywhere. The ridge ``lambda`` is still chosen by leave-one-out when every class has two examples;
below that ``DEFAULT_LAMBDA`` is used.

Every leave-one-out leaves out the whole near-duplicate group of the example (``data/groups.py``), not
only the example: a video frame or a burst shot left out alone still has its copies among the others, so the
head would look better on the support than on new scenes. A class with fewer than ``MIN_PER_CLASS`` groups
has no leave-one-out, as a class with a single example.

Levels of one answer (never a percentage):

- ``dont_know``: the image is far from every class. The distance is the mean cosine distance (1 - cosine) to
  its ``DISTANCE_K`` nearest examples. The threshold is calibrated on the support: the same distance of each
  example to the *other* examples (leave one out) has a 95th percentile, and the threshold is that value times
  ``DISTANCE_HEADROOM`` (1.1). It exists only when every class has at least ``DONT_KNOW_FROM`` (5) examples;
  below that the level does not exist.
- ``likely``: the margin (best score minus second best) is at least a threshold calibrated by leave-one-out
  on the support, so that the answers the model calls Likely are right about 90% of the time
  (``LIKELY_PRECISION``). The leave-one-out answers are ordered by margin, from the largest down, and each
  margin is a candidate threshold when the *lower confidence bound* (Wilson, ``LIKELY_Z``) of the share of
  right answers from it up is at least 90%, with at least ``LIKELY_MIN_ANSWERS`` answers. ``LIKELY_Z`` is
  1.645, the one-sided 95% bound of a single threshold. The candidates are tested as two fixed sequences
  (``likely_cutoff``), each going down from its own first count and stopping at the first threshold that
  fails: one from 30 answers, which all right can pass, and one from 61 answers, which one wrong can pass,
  so a single wrong answer near the top (a mislabeled example) never removes the level. The 5% of the
  single bound is split between them (``LIKELY_CHAIN_Z``: 3.5% and 1.5%, Bonferroni) and the threshold is
  the lower of the two. Taking the lowest passing margin anywhere would test many thresholds on the same
  answers and keep a lucky one, which delivers less than 90% on new images; the fixed sequences keep that
  risk at the level of a single bound. The same rule holds for boxes (``box_levels.py``), the same
  constants for anomaly (``anomaly.py``). With fewer than ``LIKELY_MIN_SUPPORT``
  examples the calibration is not trusted: nothing is Likely and the card says so (``likely.status``). The
  real share of right answers among the Likely ones is always measured on the reference labels
  (``ml/measure/measure.py``).
- ``uncertain``: everything else. Without a leave-one-out (a class with a single example) every answer is
  uncertain.

The result is deterministic: no random number is drawn and ties are broken by position.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from continuous_learning.labeling.classes.review import DONT_KNOW, LIKELY, UNCERTAIN

HEAD_PROTOTYPE = "prototype"
HEAD_RIDGE = "ridge"
HEAD_KNN = "knn"
HEAD_AUTO = "auto"
HEADS: tuple[str, ...] = (HEAD_PROTOTYPE, HEAD_RIDGE, HEAD_KNN)  # also the order of preference on a tie

LAMBDAS: tuple[float, ...] = tuple(10.0**power for power in range(-3, 4))
DEFAULT_LAMBDA = 1.0  # a ridge asked for without a leave-one-out
KNN_K_MAX = 5
DISTANCE_K = 3
DISTANCE_QUANTILE = 0.95
DISTANCE_HEADROOM = 1.1
DONT_KNOW_FROM = 5  # examples per class from which "Don't know" exists
LIKELY_PRECISION = 0.9
LIKELY_Z = 1.645  # one-sided 95% Wilson lower bound of the precision of Likely (see docs)
LIKELY_MIN_ANSWERS = 10  # leave-one-out answers a Likely threshold must be backed by
# Wilson bounds of the two fixed sequences of thresholds (one-sided 3.5% and 1.5%, together the 5% of
# LIKELY_Z): the first can pass with every answer right, the second only from where one wrong answer can pass
LIKELY_CHAIN_Z: tuple[float, float] = (1.812, 2.170)
LIKELY_MIN_SUPPORT = 30  # examples below which no Likely exists
COMPARE_FROM = 10  # examples per class from which the automatic head compares prototype, ridge and k-NN
LIKELY_OK = "calibrated"
LIKELY_TOO_FEW = "too_few_examples"
LIKELY_UNREACHABLE = "unreachable"
NEAR = 3  # nearest examples kept per image
TOP = 3  # classes ranked per image
CHUNK = 1024  # query rows scored at once
MIN_CLASSES = 2
MIN_PER_CLASS = 2  # the least examples per class for a leave-one-out


@dataclass(frozen=True)
class Model:
    """A head fitted on a support.

    Attributes:
        head: ``prototype``, ``ridge`` or ``knn`` (the one that answers).
        classes: the class ids, sorted; the columns of every score matrix.
        counts: examples per class, in the order of ``classes``.
        support: the support embeddings, float32 ``(n, dim)``.
        y: the class index of each support row.
        prototypes: float64 ``(classes, dim)`` unit rows (the prototype head).
        coef: float64 ``(dim, classes)`` ridge weights.
        intercept: float64 ``(classes,)`` ridge intercept.
        lam: the ridge ``lambda`` (None for the other heads).
        k: the neighbours of the k-NN head.
        margin_threshold: margin from which an answer is Likely (infinity: never).
        distance_threshold: distance from which an answer is Don't know (infinity: never).
        loo_accuracy: leave-one-out accuracy of the chosen head on the support, None without a leave-one-out.
        candidates: leave-one-out accuracy of every head that was compared (empty without a comparison).
        likely: how the threshold was calibrated: ``status`` (``calibrated``, ``too_few_examples`` or
            ``unreachable``), ``loo_answers`` (leave-one-out answers from the threshold up) and
            ``loo_precision`` (their share of right answers, None without any).
    """

    head: str
    classes: tuple[str, ...]
    counts: tuple[int, ...]
    support: np.ndarray
    y: np.ndarray
    prototypes: np.ndarray
    coef: np.ndarray
    intercept: np.ndarray
    lam: float | None
    k: int
    margin_threshold: float
    distance_threshold: float
    loo_accuracy: float | None
    candidates: dict[str, float] = field(default_factory=dict)
    likely: dict[str, object] = field(default_factory=dict)

    def describe(self) -> dict[str, object]:
        """Summarise the model for its card (the numbers that define its behaviour, never the vectors).

        Returns:
            ``head``, ``lambda``, ``k``, the two thresholds (None for infinity), the leave-one-out accuracy
            the accuracy of every head compared and the calibration of Likely.
        """
        return {
            "head": self.head,
            "lambda": self.lam,
            "k": self.k,
            "margin_threshold": finite_or_none(self.margin_threshold),
            "distance_threshold": finite_or_none(self.distance_threshold),
            "loo_accuracy": self.loo_accuracy,
            "candidates": dict(self.candidates),
            "likely": dict(self.likely),
        }

    def predict(self, vectors: np.ndarray) -> "Predictions":
        """Answer for a batch of images.

        Args:
            vectors: float32 ``(m, dim)`` L2-normalised embeddings.

        Returns:
            The answers, in the order of the rows.
        """
        parts = [
            self._predict_chunk(vectors[start : start + CHUNK]) for start in range(0, len(vectors), CHUNK)
        ]
        if not parts:
            empty = np.zeros((0, len(self.classes)))
            return Predictions(
                self.classes, empty, np.zeros((0,), int), np.zeros(0), np.zeros(0), [], empty, empty
            )
        return Predictions(
            self.classes,
            np.concatenate([part.scores for part in parts]),
            np.concatenate([part.top for part in parts]),
            np.concatenate([part.margin for part in parts]),
            np.concatenate([part.distance for part in parts]),
            [level for part in parts for level in part.level],
            np.concatenate([part.near for part in parts]),
            np.concatenate([part.near_sim for part in parts]),
        )

    def _predict_chunk(self, vectors: np.ndarray) -> "Predictions":
        """Answer for a chunk of images.

        Args:
            vectors: float32 ``(m, dim)`` L2-normalised embeddings.

        Returns:
            The answers.
        """
        sims = vectors @ self.support.T
        scores = head_scores(self, vectors, sims)
        top, margin = top_and_margin(scores)
        nearest = np.argsort(-sims, axis=1, kind="stable")[:, : max(NEAR, DISTANCE_K)]
        near_sim = np.take_along_axis(sims, nearest, axis=1).astype(np.float64)
        used = min(DISTANCE_K, len(self.support))
        distance = 1.0 - near_sim[:, :used].mean(axis=1)
        level = [
            level_of(float(dist), float(gap), self.distance_threshold, self.margin_threshold)
            for dist, gap in zip(distance, margin, strict=True)
        ]
        return Predictions(
            self.classes, scores, top, margin, distance, level, nearest[:, :NEAR], near_sim[:, :NEAR]
        )


@dataclass(frozen=True)
class Predictions:
    """The answers of a model for a batch of images.

    Attributes:
        classes: the class ids (the columns of ``scores``).
        scores: float64 ``(m, classes)``, the score of every class.
        top: the index of the best class of each image (a tie goes to the first class).
        margin: best score minus second best (the best score when there is a single class).
        distance: mean cosine distance to the nearest examples.
        level: ``likely``, ``uncertain`` or ``dont_know`` of each image.
        near: the support rows nearest to each image, most similar first, ``(m, NEAR)``.
        near_sim: their cosines.
    """

    classes: tuple[str, ...]
    scores: np.ndarray
    top: np.ndarray
    margin: np.ndarray
    distance: np.ndarray
    level: list[str]
    near: np.ndarray
    near_sim: np.ndarray

    def ranked(self, row: int, count: int = TOP) -> list[tuple[str, float]]:
        """List the best classes of one image.

        Args:
            row: the image.
            count: how many classes.

        Returns:
            ``(class id, score)`` best first.
        """
        order = np.argsort(-self.scores[row], kind="stable")[:count]
        return [(self.classes[int(index)], float(self.scores[row, index])) for index in order]


def head_arrays(model: Model) -> dict[str, np.ndarray]:
    """Give what a memory version needs to answer without the project: the head and the examples.

    Args:
        model: the model.

    Returns:
        ``head`` and ``classes`` (text arrays), ``prototypes`` ``(classes, dim)``, ``coef``
        ``(dim, classes)``, ``intercept`` ``(classes,)``, ``support`` ``(n, dim)`` and ``y`` ``(n,)`` (the
        k-NN head and the distance of "Don't know"), ``k``, ``margin_threshold`` and ``distance_threshold``
        (infinity: never).
    """
    return {
        "head": np.array(model.head),
        "classes": np.array(model.classes, dtype=str),
        "prototypes": np.asarray(model.prototypes, dtype=np.float32),
        "coef": np.asarray(model.coef, dtype=np.float32),
        "intercept": np.asarray(model.intercept, dtype=np.float32),
        "support": np.asarray(model.support, dtype=np.float32),
        "y": np.asarray(model.y, dtype=np.int64),
        "k": np.array(model.k, dtype=np.int64),
        "margin_threshold": np.array(model.margin_threshold, dtype=np.float64),
        "distance_threshold": np.array(model.distance_threshold, dtype=np.float64),
    }


def finite_or_none(value: float) -> float | None:
    """Give a number for a card, None for infinity (JSON has no infinity).

    Args:
        value: the number.

    Returns:
        The number, or None when it is infinite.
    """
    return float(value) if np.isfinite(value) else None


def level_of(distance: float, margin: float, distance_threshold: float, margin_threshold: float) -> str:
    """Give the level of one answer.

    Args:
        distance: its distance to the nearest examples.
        margin: best score minus second best.
        distance_threshold: from this distance the answer is Don't know.
        margin_threshold: from this margin the answer is Likely.

    Returns:
        ``dont_know``, ``likely`` or ``uncertain``.
    """
    if distance > distance_threshold:
        return DONT_KNOW
    return LIKELY if margin >= margin_threshold else UNCERTAIN


def class_index(labels: Sequence[str]) -> tuple[tuple[str, ...], np.ndarray]:
    """Number the classes of a support.

    Args:
        labels: the class id of each example.

    Returns:
        The sorted class ids and the index of each example's class.
    """
    classes = tuple(sorted(set(labels)))
    position = {name: number for number, name in enumerate(classes)}
    return classes, np.array([position[name] for name in labels], dtype=np.int64)


def one_hot(y: np.ndarray, classes: int) -> np.ndarray:
    """Turn class indices into a one-hot float64 matrix.

    Args:
        y: the class index of each example.
        classes: the number of classes.

    Returns:
        ``(n, classes)`` of 0 and 1.
    """
    matrix = np.zeros((len(y), classes))
    matrix[np.arange(len(y)), y] = 1.0
    return matrix


def unit_rows(matrix: np.ndarray) -> np.ndarray:
    """Scale every row to length 1 (a zero row stays zero).

    Args:
        matrix: the rows.

    Returns:
        The normalised rows.
    """
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return np.asarray(matrix / np.where(norms > 0, norms, 1.0))


def make_prototypes(x: np.ndarray, y: np.ndarray, classes: int) -> np.ndarray:
    """Compute the prototype of each class: the mean of its examples, normalised.

    Args:
        x: the support, ``(n, dim)``.
        y: the class index of each example.
        classes: the number of classes.

    Returns:
        float64 ``(classes, dim)`` unit rows.
    """
    sums = one_hot(y, classes).T @ x.astype(np.float64)
    return unit_rows(sums)


def cholesky_solve(matrix: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Solve ``matrix @ X = rhs`` for a symmetric positive definite matrix with its Cholesky factor.

    Args:
        matrix: symmetric positive definite, float64.
        rhs: the right-hand side.

    Returns:
        ``X``.
    """
    factor = np.linalg.cholesky(matrix)
    return np.linalg.solve(factor.T, np.linalg.solve(factor, rhs))


def ridge_fit(x: np.ndarray, y: np.ndarray, classes: int, lam: float) -> tuple[np.ndarray, np.ndarray]:
    """Fit a ridge regression to the one-hot classes in closed form (float64, Cholesky).

    The mean of the examples and of the targets is removed first, so the intercept is not penalised.

    Args:
        x: the support, ``(n, dim)``.
        y: the class index of each example.
        classes: the number of classes.
        lam: the ridge penalty, above 0.

    Returns:
        The weights ``(dim, classes)`` and the intercept ``(classes,)``.
    """
    data = x.astype(np.float64)
    targets = one_hot(y, classes)
    mean_x = data.mean(axis=0)
    mean_y = targets.mean(axis=0)
    centred = data - mean_x
    centred_y = targets - mean_y
    count, dim = centred.shape
    if dim <= count:
        coef = cholesky_solve(centred.T @ centred + lam * np.eye(dim), centred.T @ centred_y)
    else:
        coef = centred.T @ cholesky_solve(centred @ centred.T + lam * np.eye(count), centred_y)
    return coef, mean_y - mean_x @ coef


def knn_k(counts: Sequence[int], support: int) -> int:
    """Give the number of neighbours of the k-NN head.

    Args:
        counts: examples per class.
        support: the number of examples.

    Returns:
        ``min(5, smallest class - 1)``, at least 1 and at most the examples left when one is left out.
    """
    return max(1, min(KNN_K_MAX, min(counts) - 1, max(support - 1, 1)))


def knn_scores(sims: np.ndarray, y: np.ndarray, classes: int, k: int) -> np.ndarray:
    """Score the classes by the weighted vote of the k most similar examples.

    Args:
        sims: cosine of each query to each example, ``(m, n)``; an example to ignore has ``-inf``.
        y: the class index of each example.
        classes: the number of classes.
        k: the neighbours.

    Returns:
        ``(m, classes)``: the share of the votes of each class.
    """
    order = np.argsort(-sims, axis=1, kind="stable")[:, :k]
    weights = np.maximum(np.take_along_axis(sims, order, axis=1), 0.0).astype(np.float64)
    empty = weights.sum(axis=1) <= 0
    weights[empty] = 1.0
    votes = np.zeros((len(sims), classes))
    rows = np.repeat(np.arange(len(sims)), order.shape[1])
    np.add.at(votes, (rows, y[order].ravel()), weights.ravel())
    return np.asarray(votes / weights.sum(axis=1, keepdims=True))


def top_and_margin(scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Find the best class of each row and how far it is ahead of the second best.

    Args:
        scores: ``(m, classes)``.

    Returns:
        The index of the best class (a tie goes to the first) and the margin (the best score itself when
        there is a single class).
    """
    top = np.argmax(scores, axis=1)
    if scores.shape[1] < MIN_CLASSES:
        return top, scores[:, 0].copy() if scores.shape[1] else np.zeros(len(scores))
    ordered = np.sort(scores, axis=1)
    return top, ordered[:, -1] - ordered[:, -2]


def head_scores(model: Model, vectors: np.ndarray, sims: np.ndarray) -> np.ndarray:
    """Score the classes of some images with the head of a model.

    Args:
        model: the model.
        vectors: float32 ``(m, dim)`` queries.
        sims: their cosines to the support, ``(m, n)``.

    Returns:
        ``(m, classes)``.
    """
    if model.head == HEAD_PROTOTYPE:
        return np.asarray(vectors.astype(np.float64) @ model.prototypes.T)
    if model.head == HEAD_RIDGE:
        return np.asarray(vectors.astype(np.float64) @ model.coef + model.intercept)
    return knn_scores(sims, model.y, len(model.classes), model.k)


def wilson_lower(right: np.ndarray, total: np.ndarray, z: float = LIKELY_Z) -> np.ndarray:
    """Give the Wilson lower confidence bound of proportions.

    Args:
        right: how many were right.
        total: how many there were (above 0).
        z: standard errors below the estimate.

    Returns:
        The lower bound of each proportion.
    """
    share = right / total
    square = z * z
    centre = share + square / (2.0 * total)
    spread = z * np.sqrt(share * (1.0 - share) / total + square / (4.0 * total * total))
    return np.asarray((centre - spread) / (1.0 + square / total))


def likely_cutoff(ranked: np.ndarray, hits: np.ndarray) -> int | None:
    """Pick the last position of a ranking whose answers from the top back a Likely threshold.

    The thresholds are tested as two fixed sequences going down (``LIKELY_CHAIN_Z``): each starts at the
    smallest count at which answers with none (the first) or one (the second) wrong could pass, and stops at
    its first threshold whose Wilson lower bound of the share of right answers is under ``LIKELY_PRECISION``.
    A count below the start of a sequence can never pass it, whatever the answers are. The lower of the two
    thresholds wins. Only the ends of runs of equal scores are thresholds.

    Args:
        ranked: the scores sorted from the best down.
        hits: the cumulative count of right answers along ``ranked``.

    Returns:
        The index of the lowest threshold that passes; None when neither sequence passes its first threshold
        or the answers are fewer than its first count.
    """
    count = np.arange(1, len(ranked) + 1)
    ends = np.flatnonzero(np.append(ranked[1:] < ranked[:-1], True))
    found = [
        sequence_end(ends, count[ends], wilson_lower(hits[ends], count[ends], z) >= LIKELY_PRECISION, start)
        for z, start in zip(LIKELY_CHAIN_Z, chain_starts(), strict=True)
    ]
    passed = [end for end in found if end is not None]
    return max(passed) if passed else None


def sequence_end(ends: np.ndarray, counts: np.ndarray, passing: np.ndarray, start: int) -> int | None:
    """Walk one fixed sequence of thresholds down and give the last one before the first that fails.

    Args:
        ends: the positions of the thresholds in the ranking.
        counts: the answers from the top at each threshold.
        passing: whether each threshold passes the bound of the sequence.
        start: the count from which the sequence starts.

    Returns:
        The position of the last threshold that passes; None when the first one fails or none is reached.
    """
    last: int | None = None
    for end, total, ok in zip(ends, counts, passing, strict=True):
        if total < start:
            continue
        if not ok:
            break
        last = int(end)
    return last


def chain_starts() -> tuple[int, ...]:
    """Give the first count of each fixed sequence: the smallest that can pass with 0, then 1, wrong answers.

    Returns:
        One count per sequence (30 and 61 with the constants of this module), never below
        ``LIKELY_MIN_ANSWERS``.
    """
    totals = np.arange(1, 10_000, dtype=np.float64)
    firsts = [
        int(totals[np.argmax(wilson_lower(totals - wrong, totals, z) >= LIKELY_PRECISION)])
        for wrong, z in enumerate(LIKELY_CHAIN_Z)
    ]
    return tuple(max(LIKELY_MIN_ANSWERS, first) for first in firsts)


def first_passing_count() -> int:
    """Give the smallest count of answers that can ever back a Likely threshold (all of them right).

    Returns:
        That count (30 with the constants of this module).
    """
    return chain_starts()[0]


def margin_calibration(scores: np.ndarray, y: np.ndarray) -> tuple[float, dict[str, object]]:
    """Calibrate the margin from which an answer is Likely on the leave-one-out answers.

    Args:
        scores: the leave-one-out scores, ``(n, classes)``.
        y: the true class index of each example.

    Returns:
        The margin chosen by ``likely_cutoff`` on the answers ordered by margin (infinity when there is none
        or the support has fewer than ``LIKELY_MIN_SUPPORT`` examples), and what the
        calibration found (``status``, ``loo_answers``, ``loo_precision``; ``min_support`` too when the
        support is too small, so the card can say how many examples a Likely level needs).
    """
    if len(y) < LIKELY_MIN_SUPPORT:
        too_few = {"status": LIKELY_TOO_FEW, "loo_answers": 0, "loo_precision": None}
        return float("inf"), {**too_few, "min_support": LIKELY_MIN_SUPPORT}
    top, margin = top_and_margin(scores)
    order = np.argsort(-margin, kind="stable")
    sorted_margin = margin[order]
    right = np.cumsum(top[order] == y[order])
    last = likely_cutoff(sorted_margin, right)
    if last is None:
        return float("inf"), {"status": LIKELY_UNREACHABLE, "loo_answers": 0, "loo_precision": None}
    return float(sorted_margin[last]), {
        "status": LIKELY_OK,
        "loo_answers": last + 1,
        "loo_precision": round(float(right[last] / (last + 1)), 4),
    }
