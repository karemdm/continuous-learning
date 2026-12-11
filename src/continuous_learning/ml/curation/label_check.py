"""Label check: the labelled images whose class disagrees with a confident prediction (NumPy only).

For each labelled image two guesses are made *without* it, and averaged:

- a **neighbour vote**: the weighted vote of the ``K`` most similar labelled images (cosine on the stored
  embeddings), leaving out the image itself and every image of its own near-duplicate group, so a copy never
  vouches for its twin;
- a **cross-validated head**: a ridge head (``heads.ridge_fit``) fitted on the other folds, the folds being
  whole near-duplicate groups (group k-fold), so the image is scored by a head that never saw it or a copy
  of it.

The cut is the one of confident learning: the confidence a class has on the images labelled with it (the mean
of its probability on them) is its threshold, and an image is a **possible mislabel** when another class
passes its own threshold and is more probable than the given one. They are sorted by how far the other class
leads. It needs at least two classes with at least ``MIN_GROUPS`` near-duplicate groups each; below that the
check says so instead of guessing. Nothing is changed: relabelling or excluding is the person's action.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from continuous_learning.ml.embeddings.heads import DEFAULT_LAMBDA, knn_scores, ridge_fit, unit_rows

K = 5
FOLDS = 5
MIN_GROUPS = 3
MIN_CLASSES = 2
SHOWN_NEIGHBOURS = 3
SEED = 0


@dataclass(frozen=True)
class Suspect:
    """A labelled image whose class disagrees with a confident prediction.

    Attributes:
        image_id: the image.
        label: the class it has.
        suggested: the class the neighbours and the head say.
        score: how far the suggested class leads the given one, 0 to 1.
        neighbours: the nearest labelled images (not of its group) as ``(image id, class, cosine)``.
    """

    image_id: str
    label: str
    suggested: str
    score: float
    neighbours: tuple[tuple[str, str, float], ...]


@dataclass(frozen=True)
class LabelCheck:
    """The result of the label check.

    Attributes:
        enough: whether there are enough labelled images and groups to check.
        checked: how many images were checked.
        suspects: the possible mislabels, the most doubtful first.
    """

    enough: bool
    checked: int
    suspects: tuple[Suspect, ...]


def groups_per_class(labels: Sequence[str], groups: Sequence[str]) -> dict[str, int]:
    """Count the near-duplicate groups of each class.

    Args:
        labels: the class of each image.
        groups: the near-duplicate group of each image.

    Returns:
        The number of distinct groups by class.
    """
    found: dict[str, set[str]] = {}
    for name, group in zip(labels, groups, strict=True):
        found.setdefault(name, set()).add(group)
    return {name: len(items) for name, items in found.items()}


def folds_of(groups: Sequence[str], folds: int = FOLDS) -> np.ndarray:
    """Assign every image to a fold, whole groups together (deterministic).

    Args:
        groups: the near-duplicate group of each image.
        folds: how many folds.

    Returns:
        The fold of each image.
    """
    names = sorted(set(groups))
    order = np.random.default_rng(SEED).permutation(len(names))
    fold_of_group = {names[index]: place % folds for place, index in enumerate(order)}
    return np.array([fold_of_group[group] for group in groups], dtype=np.int64)


def head_probabilities(x: np.ndarray, y: np.ndarray, classes: int, groups: Sequence[str]) -> np.ndarray:
    """Score every image with a ridge head fitted on the other folds (group k-fold).

    Args:
        x: the unit embeddings, ``(n, dim)``.
        y: the class index of each image.
        classes: the number of classes.
        groups: the near-duplicate group of each image.

    Returns:
        ``(n, classes)`` shares that sum to 1; a uniform row where no head could be fitted.
    """
    folds = max(2, min(FOLDS, len(set(groups))))
    fold = folds_of(groups, folds)
    scores = np.full((len(y), classes), 1.0 / classes)
    for number in range(folds):
        test = fold == number
        train = ~test
        if not test.any() or len(set(y[train].tolist())) < MIN_CLASSES:
            continue
        coef, intercept = ridge_fit(x[train], y[train], classes, DEFAULT_LAMBDA)
        raw = np.maximum(x[test].astype(np.float64) @ coef + intercept, 0.0)
        total = raw.sum(axis=1, keepdims=True)
        scores[test] = np.where(total > 0, raw / np.where(total > 0, total, 1.0), 1.0 / classes)
    return scores


def neighbour_probabilities(
    x: np.ndarray, y: np.ndarray, classes: int, groups: Sequence[str]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vote the class of every image from its labelled neighbours outside its own group.

    Args:
        x: the unit embeddings, ``(n, dim)``.
        y: the class index of each image.
        classes: the number of classes.
        groups: the near-duplicate group of each image.

    Returns:
        The vote shares ``(n, classes)``, whether each image has a neighbour to vote (``(n,)``) and the
        masked similarities ``(n, n)`` (minus infinity for itself and its own group).
    """
    sims = (x @ x.T).astype(np.float64)
    same = np.array(groups)[:, None] == np.array(groups)[None, :]
    sims[same] = -np.inf
    votes = knn_scores(sims, y, classes, K)
    return votes, np.isfinite(sims).any(axis=1), sims


def check_labels(
    ids: Sequence[str], vectors: np.ndarray, labels: Sequence[str], groups: Sequence[str]
) -> LabelCheck:
    """Find the labelled images whose class disagrees with a confident prediction.

    Args:
        ids: the labelled image ids, one per row of ``vectors``.
        vectors: float32 (n, dim) embeddings.
        labels: the class of each image.
        groups: the near-duplicate group of each image (an image alone is its own group).

    Returns:
        The check; ``enough`` is false (and there are no suspects) below two classes with ``MIN_GROUPS``
        groups each.
    """
    counts = groups_per_class(labels, groups)
    if sum(1 for value in counts.values() if value >= MIN_GROUPS) < MIN_CLASSES:
        return LabelCheck(False, len(ids), ())
    names = sorted(counts)
    y = np.array([names.index(name) for name in labels], dtype=np.int64)
    x = unit_rows(np.asarray(vectors, dtype=np.float64))
    votes, has_neighbour, sims = neighbour_probabilities(x, y, len(names), groups)
    probability = 0.5 * votes + 0.5 * head_probabilities(x, y, len(names), groups)
    probability[~has_neighbour] = 1.0 / len(names)
    own = np.array(
        [probability[y == index, index].mean() if (y == index).any() else 1.0 for index in range(len(names))]
    )
    suspects = []
    for row in np.nonzero(has_neighbour)[0].tolist():
        passing = [
            index for index in range(len(names)) if index != y[row] and probability[row, index] >= own[index]
        ]
        if not passing:
            continue
        best = max(passing, key=lambda index: probability[row, index])
        lead = float(probability[row, best] - probability[row, y[row]])
        if lead > 0:
            nearest = np.argsort(-sims[row], kind="stable")[:SHOWN_NEIGHBOURS]
            neighbours = tuple(
                (ids[item], labels[item], float(sims[row, item]))
                for item in nearest
                if np.isfinite(sims[row, item])
            )
            suspects.append(Suspect(ids[row], labels[row], names[best], lead, neighbours))
    suspects.sort(key=lambda item: (-item.score, item.image_id))
    return LabelCheck(True, int(has_neighbour.sum()), tuple(suspects))
