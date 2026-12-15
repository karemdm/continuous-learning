"""Fit a head on a support and calibrate its levels by leave-one-out.

The leave-one-out scores of the three heads of ``heads.py`` (prototype, ridge, k-NN), the thresholds of the
levels calibrated on them (``heads.margin_calibration`` for Likely, the distance for Don't know) and ``fit``,
which picks the head and builds the ``Model``. The rules and the constants are described in ``heads.py``.

Each example is left out with its whole near-duplicate group (``group``: the group index of each example;
an example of its own group is left out alone), so the scores are those of a new scene, not of a copy.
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
    LAMBDAS,
    LIKELY_TOO_FEW,
    MIN_CLASSES,
    MIN_PER_CLASS,
    Model,
    cholesky_solve,
    class_index,
    knn_k,
    knn_scores,
    make_prototypes,
    margin_calibration,
    one_hot,
    ridge_fit,
    unit_rows,
)


def group_index(groups: Sequence[str] | None, count: int) -> np.ndarray:
    """Number the near-duplicate groups of the examples.

    Args:
        groups: the group id of each example; None when every example is its own group.
        count: the examples.

    Returns:
        The group index of each example, ``(count,)``.
    """
    if groups is None:
        return np.arange(count)
    if len(groups) != count:
        raise ValueError("the support needs one group per embedding")
    return np.unique(np.asarray([str(item) for item in groups]), return_inverse=True)[1].reshape(-1)


def same_group(group: np.ndarray) -> np.ndarray:
    """Tell which pairs of examples share a group.

    Args:
        group: the group index of each example.

    Returns:
        ``(n, n)`` booleans, True on the diagonal.
    """
    return np.asarray(group[:, None] == group[None, :])


def groups_per_class(y: np.ndarray, group: np.ndarray, classes: int) -> tuple[int, ...]:
    """Count the groups that hold each class.

    Args:
        y: the class index of each example.
        group: the group index of each example.
        classes: the number of classes.

    Returns:
        The number of distinct groups of each class.
    """
    return tuple(len(np.unique(group[y == label])) for label in range(classes))


def loo_prototype_scores(x: np.ndarray, y: np.ndarray, classes: int, group: np.ndarray) -> np.ndarray:
    """Give the leave-one-out scores of the prototype head (the group of the example leaves every mean).

    Args:
        x: the support (every class needs two groups or more).
        y: the class index of each example.
        classes: the number of classes.
        group: the group index of each example.

    Returns:
        ``(n, classes)``.
    """
    data = x.astype(np.float64)
    scores = np.zeros((len(y), classes))
    for label in range(classes):
        inside = y == label
        by_group = np.zeros((int(group.max()) + 1, data.shape[1]))
        np.add.at(by_group, group[inside], data[inside])
        rest = data[inside].sum(axis=0) - by_group[group]  # the class without the group of each example
        scores[:, label] = np.einsum("ij,ij->i", data, unit_rows(rest))
    return scores


def loo_knn_scores(x: np.ndarray, y: np.ndarray, classes: int, k: int, group: np.ndarray) -> np.ndarray:
    """Give the leave-one-out scores of the k-NN head (no example of the same group votes).

    Args:
        x: the support.
        y: the class index of each example.
        classes: the number of classes.
        k: the neighbours.
        group: the group index of each example.

    Returns:
        ``(n, classes)``.
    """
    sims = (x @ x.T).astype(np.float64)
    sims[same_group(group)] = -np.inf
    return knn_scores(sims, y, classes, k)


def loo_distance(x: np.ndarray, group: np.ndarray) -> np.ndarray:
    """Give the distance of each example to the other groups (the mean cosine distance to its nearest ones).

    Args:
        x: the support.
        group: the group index of each example.

    Returns:
        ``(n,)``; an example with no other group gives 0.
    """
    count = len(x)
    if count < MIN_CLASSES:
        return np.zeros(count)
    sims = (x @ x.T).astype(np.float64)
    sims[same_group(group)] = -np.inf
    nearest = -np.sort(-sims, axis=1)[:, : min(DISTANCE_K, count - 1)]
    known = np.isfinite(nearest)
    found = known.sum(axis=1)
    mean = np.where(known, nearest, 0.0).sum(axis=1) / np.maximum(found, 1)
    return np.asarray(np.where(found > 0, 1.0 - mean, 0.0))


def ridge_loo_scores(x: np.ndarray, y: np.ndarray, classes: int, lam: float, group: np.ndarray) -> np.ndarray:
    """Give the leave-one-out scores of a ridge without refitting it.

    For a ridge with an unpenalised intercept the fitted values are ``H y`` with
    ``H = 11'/n + Kc (Kc + lam I)^-1`` (``Kc`` the Gram matrix of the centred examples), and the residuals
    of a group ``g`` left out are ``(I - H_gg)^-1 e_g`` (``e_i / (1 - H_ii)`` for an example alone).

    Args:
        x: the support, ``(n, dim)``.
        y: the class index of each example.
        classes: the number of classes.
        lam: the ridge penalty.
        group: the group index of each example.

    Returns:
        The score of every class for every example when its group is left out, ``(n, classes)``.
    """
    data = x.astype(np.float64)
    targets = one_hot(y, classes)
    centred = data - data.mean(axis=0)
    gram = centred @ centred.T
    count = len(data)
    hat = gram @ cholesky_solve(gram + lam * np.eye(count), np.eye(count)) + 1.0 / count
    error = targets - hat @ targets
    residual = error / (1.0 - np.diag(hat))[:, None]
    sizes = np.bincount(group)
    for index in np.flatnonzero(sizes > 1):
        rows = np.flatnonzero(group == index)
        residual[rows] = np.linalg.solve(np.eye(len(rows)) - hat[np.ix_(rows, rows)], error[rows])
    return np.asarray(targets - residual)


def choose_lambda(x: np.ndarray, y: np.ndarray, classes: int, group: np.ndarray) -> tuple[float, np.ndarray]:
    """Choose the ridge penalty by leave-one-out (the smallest squared error; a tie goes to the larger one).

    Args:
        x: the support, ``(n, dim)``.
        y: the class index of each example.
        classes: the number of classes.
        group: the group index of each example.

    Returns:
        The penalty and the leave-one-out scores with it.
    """
    targets = one_hot(y, classes)
    best: tuple[float, float, np.ndarray] | None = None
    for lam in LAMBDAS:
        scores = ridge_loo_scores(x, y, classes, lam, group)
        error = float(np.mean((scores - targets) ** 2))
        if best is None or error <= best[0] + 1e-12:
            best = (error, lam, scores)
    assert best is not None
    return best[1], best[2]


def loo_by_head(
    x: np.ndarray, y: np.ndarray, classes: int, counts: Sequence[int], group: np.ndarray
) -> dict[str, tuple[np.ndarray, float | None]]:
    """Give the leave-one-out scores of every head.

    Args:
        x: the support.
        y: the class index of each example.
        classes: the number of classes.
        counts: examples per class.
        group: the group index of each example.

    Returns:
        For each head in ``HEADS``: the scores and, for the ridge, the penalty chosen (None otherwise).
    """
    lam, ridge = choose_lambda(x, y, classes, group)
    return {
        HEAD_PROTOTYPE: (loo_prototype_scores(x, y, classes, group), None),
        HEAD_RIDGE: (ridge, lam),
        HEAD_KNN: (loo_knn_scores(x, y, classes, knn_k(counts, len(y)), group), None),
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


def fit(
    x: np.ndarray, labels: Sequence[str], head: str = HEAD_AUTO, groups: Sequence[str] | None = None
) -> Model:
    """Fit a head on a support and calibrate its levels.

    Args:
        x: float32 ``(n, dim)`` L2-normalised embeddings of the examples.
        labels: the class id of each example.
        head: ``auto`` (ridge, or the best head by leave-one-out when every class has ``COMPARE_FROM``
            examples), ``prototype``, ``ridge`` or ``knn``.
        groups: the near-duplicate group of each example, left out together; None when every example is its
            own group.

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
    group = group_index(groups, len(y))
    comparable = min(groups_per_class(y, group, classes)) >= MIN_PER_CLASS
    loo = loo_by_head(data, y, classes, counts, group) if comparable else {}
    candidates = {name: accuracy_of(scores, y) for name, (scores, _) in loo.items()}
    chosen = head
    if head == HEAD_AUTO:
        chosen = HEAD_RIDGE
        if loo and min(counts) >= COMPARE_FROM:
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
        distance_limit = float(np.quantile(loo_distance(data, group), DISTANCE_QUANTILE)) * DISTANCE_HEADROOM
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
