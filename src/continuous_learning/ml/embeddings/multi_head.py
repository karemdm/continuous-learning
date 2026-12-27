"""The head of a project with several classes per image: one sigmoid per class and a threshold per class.

NumPy only, like ``heads.py``. Each class is a yes/no question on the embedding of the whole image:

- **Head.** An L2-regularised logistic regression per class (one-vs-rest) on the unit embeddings, fitted by
  full-batch gradient descent with the step of its Lipschitz bound, so the same support gives the same head.
  The probability of a class is the sigmoid of its score; an image is suggested every class whose probability
  reaches the threshold of that class. An image marked "none of these" teaches "no" for every class.
- **Thresholds.** The threshold of a class is the one that gives its best F1 (``best_threshold``). It is
  chosen on the images kept to measure when the class shows on at least ``THRESHOLD_FLOOR`` of them, else on
  the out-of-fold probabilities of the support (``out_of_fold``: each near-duplicate group is scored by a
  head fitted without it), else it is ``DEFAULT_THRESHOLD``.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from continuous_learning.core.storage import JsonObject
from continuous_learning.ml.embeddings.heads import unit_rows

DEFAULT_THRESHOLD = 0.5
DEFAULT = "default"  # the source of a threshold no images chose
THRESHOLD_FLOOR = 5  # images that show a class among the ones a threshold is chosen on
PENALTY = 1e-2  # the L2 penalty of the logistic regression, per example
STEPS = 400
FOLDS = 5
MULTI_HEAD = "sigmoid"


@dataclass(frozen=True)
class MultiModel:
    """A fitted head of several classes per image.

    Attributes:
        classes: the class ids, in the order of the columns.
        weights: ``(dim, classes)``.
        bias: ``(classes,)``.
        thresholds: the threshold of each class, from 0 to 1.
        threshold_source: where each threshold was chosen: ``measure``, ``support`` or ``default``.
        likely_from: the sureness from which a suggestion is Likely (``multi_levels.py``); None: nothing is.
        likely: how that level was chosen, for the card (``multi_levels.choose_likely``).
    """

    classes: tuple[str, ...]
    weights: np.ndarray
    bias: np.ndarray
    thresholds: np.ndarray
    threshold_source: tuple[str, ...]
    likely_from: float | None = None
    likely: JsonObject = field(default_factory=dict)

    def probabilities(self, vectors: np.ndarray) -> np.ndarray:
        """Give the probability of each class for some embeddings.

        Args:
            vectors: ``(n, dim)``.

        Returns:
            ``(n, classes)`` from 0 to 1.
        """
        return sigmoid(unit_rows(vectors.astype(np.float64)) @ self.weights + self.bias)

    @property
    def head(self) -> str:
        """Give the name of the head (what the card and the result of the job name).

        Returns:
            ``sigmoid``.
        """
        return MULTI_HEAD

    def describe(self) -> JsonObject:
        """Describe the head for the card of the version.

        Returns:
            ``kind``, per class its ``threshold`` and where it was chosen (``source``), and ``likely``.
        """
        return {
            "kind": MULTI_HEAD,
            "thresholds": {
                name: {"threshold": round(float(value), 4), "source": source}
                for name, value, source in zip(
                    self.classes, self.thresholds, self.threshold_source, strict=True
                )
            },
            "likely": dict(self.likely),
        }

    def arrays(self) -> dict[str, np.ndarray]:
        """Give what is kept of the head next to the card.

        Returns:
            ``kind``, ``classes``, ``weights``, ``bias`` and ``thresholds``.
        """
        return {
            "kind": np.asarray(MULTI_HEAD),
            "classes": np.asarray(self.classes),
            "weights": self.weights.astype(np.float32),
            "bias": self.bias.astype(np.float32),
            "thresholds": self.thresholds.astype(np.float32),
        }


def sigmoid(scores: np.ndarray) -> np.ndarray:
    """Squash scores into probabilities without overflow.

    Args:
        scores: any shape.

    Returns:
        The same shape, from 0 to 1.
    """
    return np.asarray(0.5 * (1.0 + np.tanh(0.5 * scores)))


def is_multi_head(arrays: Mapping[str, np.ndarray]) -> bool:
    """Tell whether a kept head is one of several classes per image (``MultiModel.arrays``).

    Args:
        arrays: the content of ``head.npz`` by name.

    Returns:
        True for a head of one sigmoid per class.
    """
    return "kind" in arrays and str(arrays["kind"]) == MULTI_HEAD


def multi_from_arrays(arrays: Mapping[str, np.ndarray], head: JsonObject) -> MultiModel:
    """Rebuild the head a version kept so it answers again, with the levels of its card.

    Args:
        arrays: the content of ``head.npz`` (``MultiModel.arrays``).
        head: the ``head`` of the card (``MultiModel.describe``): where each threshold was chosen and the
            sureness from which a suggestion is Likely.

    Returns:
        The model.
    """
    classes = tuple(str(name) for name in arrays["classes"])
    kept = head.get("thresholds") or {}
    likely = dict(head.get("likely") or {})
    return MultiModel(
        classes=classes,
        weights=np.asarray(arrays["weights"], dtype=np.float64),
        bias=np.asarray(arrays["bias"], dtype=np.float64),
        thresholds=np.asarray(arrays["thresholds"], dtype=np.float64),
        threshold_source=tuple(str((kept.get(name) or {}).get("source", DEFAULT)) for name in classes),
        likely_from=None if likely.get("from") is None else float(likely["from"]),
        likely=likely,
    )


def targets_of(labels: Sequence[Sequence[str]], classes: Sequence[str]) -> np.ndarray:
    """Turn the classes of each image into a matrix of yes and no.

    Args:
        labels: the classes of each image (empty: none of these).
        classes: the class ids of the columns.

    Returns:
        ``(n, classes)`` booleans.
    """
    column = {name: number for number, name in enumerate(classes)}
    matrix = np.zeros((len(labels), len(classes)), dtype=bool)
    for row, names in enumerate(labels):
        for name in names:
            if name in column:
                matrix[row, column[name]] = True
    return matrix


def fit_logistic(
    x: np.ndarray, targets: np.ndarray, penalty: float = PENALTY
) -> tuple[np.ndarray, np.ndarray]:
    """Fit one logistic regression per class by full-batch gradient descent.

    Args:
        x: the unit embeddings, ``(n, dim)``.
        targets: ``(n, classes)`` booleans.
        penalty: the L2 penalty on the weights (not on the bias).

    Returns:
        The weights ``(dim, classes)`` and the bias ``(classes,)``.
    """
    data = x.astype(np.float64)
    truth = targets.astype(np.float64)
    count = max(len(data), 1)
    step = 1.0 / (0.25 * (np.linalg.norm(data, 2) ** 2 + count) / count + penalty)
    weights = np.zeros((data.shape[1], truth.shape[1]))
    bias = np.zeros(truth.shape[1])
    for _ in range(STEPS):
        error = sigmoid(data @ weights + bias) - truth
        weights -= step * (data.T @ error / count + penalty * weights)
        bias -= step * error.mean(axis=0)
    return weights, bias


def fold_of(groups: Sequence[str], folds: int) -> np.ndarray:
    """Spread near-duplicate groups over folds, the same way every time.

    Args:
        groups: the group of each image.
        folds: the number of folds.

    Returns:
        The fold of each image, ``(n,)``.
    """
    names, index = np.unique(np.asarray([str(item) for item in groups]), return_inverse=True)
    order = np.argsort([hash_text(str(name)) for name in names], kind="stable")
    place = np.empty(len(names), dtype=np.int64)
    place[order] = np.arange(len(names)) % max(folds, 1)
    return place[index.reshape(-1)]


def hash_text(text: str) -> int:
    """Give a stable number for a text (the built-in hash changes between runs).

    Args:
        text: the text.

    Returns:
        A 32-bit number.
    """
    value = 2166136261
    for byte in text.encode("utf-8"):
        value = ((value ^ byte) * 16777619) & 0xFFFFFFFF
    return value


def out_of_fold(x: np.ndarray, targets: np.ndarray, groups: Sequence[str]) -> np.ndarray:
    """Score each example with a head fitted without its fold (whole near-duplicate groups).

    Args:
        x: the unit embeddings of the support.
        targets: ``(n, classes)`` booleans.
        groups: the group of each example.

    Returns:
        ``(n, classes)`` probabilities; all ``DEFAULT_THRESHOLD`` with fewer than two folds.
    """
    folds = min(FOLDS, len(set(groups)))
    found = np.full(targets.shape, DEFAULT_THRESHOLD)
    if folds < 2:
        return found
    fold = fold_of(groups, folds)
    for number in range(folds):
        inside = fold == number
        weights, bias = fit_logistic(x[~inside], targets[~inside])
        found[inside] = sigmoid(x[inside] @ weights + bias)
    return found


def best_threshold(truth: np.ndarray, probability: np.ndarray) -> float:
    """Choose the threshold of one class that gives its best F1.

    Args:
        truth: whether each image shows the class.
        probability: the probability of the class for each image.

    Returns:
        The midpoint between the lowest probability kept and the next one below (``DEFAULT_THRESHOLD`` when
        no image shows the class); ties go to the higher threshold.
    """
    if not truth.any():
        return DEFAULT_THRESHOLD
    order = np.argsort(-probability, kind="stable")
    ranked = probability[order]
    hits = np.cumsum(truth[order])
    kept = np.arange(1, len(ranked) + 1)
    f1 = 2 * hits / (kept + truth.sum())
    distinct = np.r_[ranked[1:] < ranked[:-1], True]  # a cut only between different probabilities
    best = int(np.flatnonzero(distinct)[np.argmax(f1[distinct])])
    below = ranked[best + 1] if best + 1 < len(ranked) else 0.0
    return float((ranked[best] + below) / 2)


def choose_thresholds(
    support: tuple[np.ndarray, np.ndarray], measured: tuple[np.ndarray, np.ndarray]
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Choose the threshold of each class: on the images kept to measure, else on the support, else 0.5.

    Args:
        support: the truth and the out-of-fold probabilities of the support.
        measured: the truth and the probabilities of the images kept to measure.

    Returns:
        The thresholds and where each was chosen (``measure``, ``support`` or ``default``).
    """
    thresholds: list[float] = []
    sources: list[str] = []
    for column in range(support[0].shape[1]):
        for name, (truth, probability) in (("measure", measured), ("support", support)):
            if truth[:, column].sum() >= THRESHOLD_FLOOR:
                thresholds.append(best_threshold(truth[:, column], probability[:, column]))
                sources.append(name)
                break
        else:
            thresholds.append(DEFAULT_THRESHOLD)
            sources.append(DEFAULT)
    return np.asarray(thresholds), tuple(sources)


def crossfit_thresholds(
    truth: np.ndarray, probability: np.ndarray, groups: Sequence[str], fallback: np.ndarray
) -> np.ndarray:
    """Give each image the thresholds chosen on the other folds only (whole near-duplicate groups).

    Args:
        truth: ``(n, classes)`` booleans.
        probability: their probabilities.
        groups: the group of each image.
        fallback: the threshold of each class when the other folds cannot choose one.

    Returns:
        ``(n, classes)``: the threshold of each class each image is answered with.
    """
    cuts = np.broadcast_to(np.asarray(fallback, dtype=np.float64), truth.shape).copy()
    folds = min(FOLDS, len(set(groups)))
    if folds < 2:
        return cuts
    fold = fold_of(groups, folds)
    for number in range(folds):
        inside = fold == number
        for column in range(truth.shape[1]):
            others = truth[~inside, column]
            if others.sum() >= THRESHOLD_FLOOR:
                cuts[inside, column] = best_threshold(others, probability[~inside, column])
    return cuts


def crossfit_answers(
    truth: np.ndarray, probability: np.ndarray, groups: Sequence[str], fallback: np.ndarray
) -> np.ndarray:
    """Answer the images kept to measure with thresholds chosen on the other folds only.

    Args:
        truth: ``(n, classes)`` booleans of the images kept to measure.
        probability: their probabilities.
        groups: the group of each image.
        fallback: the threshold of each class when the other folds cannot choose one.

    Returns:
        ``(n, classes)`` booleans: the classes the model gives each image.
    """
    return np.asarray(probability >= crossfit_thresholds(truth, probability, groups, fallback))
