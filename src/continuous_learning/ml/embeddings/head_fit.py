"""Fit a head on a support and calibrate its levels by leave-one-out.

The leave-one-out scores of the three heads of ``heads.py`` (prototype, ridge, k-NN), the thresholds of the
levels calibrated on them (``heads.margin_calibration`` for Likely, the distance for Don't know) and ``fit``,
which picks the head and builds the ``Model``. The rules and the constants are described in ``heads.py``.
"""

from collections.abc import Sequence

import numpy as np

from continuous_learning.ml.embeddings.heads import (
    COMPARE_FROM,
    DEFAULT_LAMBDA,
    DISTANCE_HEADROOM,
    DISTANCE_K,
    DISTANCE_QUANTILE,
    DONT_KNOW_FROM,
    HEAD_AUTO,
    HEAD_KNN,
    HEAD_PROTOTYPE,
    HEAD_RIDGE,
    HEADS,
    LIKELY_TOO_FEW,
    MIN_CLASSES,
    MIN_PER_CLASS,
    Model,
    choose_lambda,
    class_index,
    knn_k,
    knn_scores,
    make_prototypes,
    margin_calibration,
    one_hot,
    ridge_fit,
    unit_rows,
)


def loo_prototype_scores(x: np.ndarray, y: np.ndarray, classes: int) -> np.ndarray:
    """Give the leave-one-out scores of the prototype head (the example leaves the mean of its own class).

    Args:
        x: the support (every class needs two examples or more).
        y: the class index of each example.
        classes: the number of classes.

    Returns:
        ``(n, classes)``.
    """
    data = x.astype(np.float64)
    prototypes = make_prototypes(x, y, classes)
    scores = data @ prototypes.T
    sums = one_hot(y, classes).T @ data
    own = sums[y] - data  # the sum of the class of each example without it
    scores[np.arange(len(y)), y] = np.einsum("ij,ij->i", data, unit_rows(own))
    return np.asarray(scores)


def loo_knn_scores(x: np.ndarray, y: np.ndarray, classes: int, k: int) -> np.ndarray:
    """Give the leave-one-out scores of the k-NN head (an example never votes for itself).

    Args:
        x: the support.
        y: the class index of each example.
        classes: the number of classes.
        k: the neighbours.

    Returns:
        ``(n, classes)``.
    """
    sims = (x @ x.T).astype(np.float64)
    np.fill_diagonal(sims, -np.inf)
    return knn_scores(sims, y, classes, k)


def loo_distance(x: np.ndarray) -> np.ndarray:
    """Give the distance of each example to the others (the mean cosine distance to its nearest ones).

    Args:
        x: the support.

    Returns:
        ``(n,)``; empty-handed supports (one example) give 0.
    """
    count = len(x)
    if count < MIN_CLASSES:
        return np.zeros(count)
    sims = (x @ x.T).astype(np.float64)
    np.fill_diagonal(sims, -np.inf)
    nearest = -np.sort(-sims, axis=1)[:, : min(DISTANCE_K, count - 1)]
    return np.asarray(1.0 - nearest.mean(axis=1))


def loo_by_head(
    x: np.ndarray, y: np.ndarray, classes: int, counts: Sequence[int]
) -> dict[str, tuple[np.ndarray, float | None]]:
    """Give the leave-one-out scores of every head.

    Args:
        x: the support.
        y: the class index of each example.
        classes: the number of classes.
        counts: examples per class.

    Returns:
        For each head in ``HEADS``: the scores and, for the ridge, the penalty chosen (None otherwise).
    """
    lam, ridge = choose_lambda(x, y, classes)
    return {
        HEAD_PROTOTYPE: (loo_prototype_scores(x, y, classes), None),
        HEAD_RIDGE: (ridge, lam),
        HEAD_KNN: (loo_knn_scores(x, y, classes, knn_k(counts, len(y))), None),
    }


def accuracy_of(scores: np.ndarray, y: np.ndarray) -> float:
    """Give the share of examples whose best class is right.

    Args:
        scores: ``(n, classes)``.
        y: the true class index of each example.

    Returns:
        The accuracy.
    """
    return float(np.mean(np.argmax(scores, axis=1) == y))


def fit(x: np.ndarray, labels: Sequence[str], head: str = HEAD_AUTO) -> Model:
    """Fit a head on a support and calibrate its levels.

    Args:
        x: float32 ``(n, dim)`` L2-normalised embeddings of the examples.
        labels: the class id of each example.
        head: ``auto`` (ridge, or the best head by leave-one-out when every class has ``COMPARE_FROM``
            examples), ``prototype``, ``ridge`` or ``knn``.

    Returns:
        The model.

    Raises:
        ValueError: if there is no example, the lengths differ, the head is unknown, or fewer than two
            classes have examples.
    """
    if not len(labels) or len(labels) != len(x):
        raise ValueError("the support needs one class id per embedding")
    if head != HEAD_AUTO and head not in HEADS:
        raise ValueError(f"unknown head {head}")
    names, y = class_index(labels)
    if len(names) < MIN_CLASSES:
        raise ValueError("the support needs at least two classes")
    data = np.ascontiguousarray(x, dtype=np.float32)
    counts = tuple(int(count) for count in np.bincount(y, minlength=len(names)))
    classes = len(names)
    comparable = min(counts) >= MIN_PER_CLASS
    loo = loo_by_head(data, y, classes, counts) if comparable else {}
    candidates = {name: accuracy_of(scores, y) for name, (scores, _) in loo.items()}
    chosen = head
    if head == HEAD_AUTO:
        chosen = HEAD_RIDGE
        if min(counts) >= COMPARE_FROM:
            chosen = max(HEADS, key=lambda name: (candidates[name], -HEADS.index(name)))
    lam = loo[HEAD_RIDGE][1] if comparable else DEFAULT_LAMBDA
    coef, intercept = ridge_fit(data, y, classes, lam if lam is not None else DEFAULT_LAMBDA)
    margin_limit, calibration = (
        margin_calibration(loo[chosen][0], y)
        if comparable
        else (float("inf"), {"status": LIKELY_TOO_FEW, "loo_answers": 0, "loo_precision": None})
    )
    distance_limit = float("inf")
    if comparable and min(counts) >= DONT_KNOW_FROM:
        distance_limit = float(np.quantile(loo_distance(data), DISTANCE_QUANTILE)) * DISTANCE_HEADROOM
    return Model(
        head=chosen,
        classes=names,
        counts=counts,
        support=data,
        y=y,
        prototypes=make_prototypes(data, y, classes),
        coef=coef,
        intercept=intercept,
        lam=lam if chosen == HEAD_RIDGE else None,
        k=knn_k(counts, len(y)),
        margin_threshold=margin_limit,
        distance_threshold=distance_limit,
        loo_accuracy=candidates.get(chosen),
        candidates=candidates,
        likely=calibration,
    )
