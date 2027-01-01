"""Label check: the labelled images whose class disagrees with a confident prediction (NumPy only).

For each labelled image two guesses are made *without* it, and averaged:

- a **neighbour vote**: the weighted vote of the ``K`` most similar labelled images (cosine on the stored
  embeddings), leaving out the image itself and every image of its own group (its near-duplicate group joined
  with the frames of its video, ``data/groups.measure_groups``), so a copy or a nearby frame never vouches
  for its twin;
- a **cross-validated head**: a ridge head (``heads.ridge_fit``) fitted on the other folds, the folds being
  whole groups (group k-fold), so the image is scored by a head that never saw it or a copy of it.

The cut is the one of confident learning: the confidence a class has on the images labelled with it (the
mean of its probability on them) is its threshold, and an image is a **possible mislabel** when another class
passes its own threshold and leads the given one by at least ``MIN_LEAD`` (a quarter of the probability): a
smaller lead is a doubt between classes that look alike to the embedding, not a sign of a wrong label
(Magnetic Tile, DINOv2 ViT-S/14: on 130 images with correct labels, 10 of the 17 flags led by less than 0.25,
while 60 of 63 labels changed on purpose led by more). They are sorted by how far the other class leads. It
needs at least two classes with at least ``MIN_GROUPS`` near-duplicate groups each; below that the check says
so instead of guessing. Nothing is changed: relabelling or excluding is the person's action.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from continuous_learning.ml.embeddings.heads import DEFAULT_LAMBDA, ridge_fit, unit_rows

K = 5
FOLDS = 5
MIN_GROUPS = 3
MIN_CLASSES = 2
SHOWN_NEIGHBOURS = 3
MIN_LEAD = 0.25  # how far the other class must lead the given one
BLOCK = 128  # rows of similarities computed at once
SEED = 0


@dataclass(frozen=True)
class Suspect:
    """A labelled image whose class disagrees with a confident prediction.

    Attributes:
        image_id: the image.
        label: the class it has.
        suggested: the class the neighbours and the head say.
        score: how far the suggested class leads the given one, 0 to 1.
        share: the probability of the suggested class (the given one has ``share - score``).
        neighbours: the nearest labelled images (not of its group) as ``(image id, class, cosine)``.
    """

    image_id: str
    label: str
    suggested: str
    score: float
    share: float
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
    x: np.ndarray,
    y: np.ndarray,
    classes: int,
    groups: Sequence[str],
    report: Callable[[int, int], None] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vote the class of every image from its labelled neighbours outside its own group.

    The similarities are computed ``BLOCK`` rows at a time and only the ``K`` nearest of each image are
    kept, so the memory grows with the number of images, not with its square. The vote is the one of
    ``heads.knn_scores``: the most similar first, a tie to the lower index, and an image left out (itself and
    its own group) never weighs.

    Args:
        x: the unit embeddings, ``(n, dim)``.
        y: the class index of each image.
        classes: the number of classes.
        groups: the near-duplicate group of each image.
        report: called after each block with the images done and the total; it may raise to stop.

    Returns:
        The vote shares ``(n, classes)``, whether each image has a neighbour to vote (``(n,)``), and the ``K``
        nearest of each image, most similar first: their indices and similarities ``(n, K)`` (minus infinity
        for an image left out).
    """
    count = len(y)
    codes = np.unique(np.asarray(groups), return_inverse=True)[1].reshape(-1)
    k = min(K, count)
    votes = np.zeros((count, classes))
    nearest = np.zeros((count, k), dtype=np.int64)
    near_sims = np.full((count, k), -np.inf)
    rank = -2.0 - np.arange(count) / max(count, 1)  # below any cosine: a left-out image ranks by its index
    for start in range(0, count, BLOCK):
        stop = min(count, start + BLOCK)
        block = x[start:stop] @ x.T
        left_out = codes[start:stop, None] == codes[None, :]
        key = np.where(left_out, rank[None, :], block)
        top = np.argpartition(-key, k - 1, axis=1)[:, :k]
        order = np.take_along_axis(top, np.lexsort((top, -np.take_along_axis(key, top, axis=1))), axis=1)
        sims = np.where(
            np.take_along_axis(left_out, order, axis=1), -np.inf, np.take_along_axis(block, order, axis=1)
        )
        weights = np.maximum(sims, 0.0)
        weights[weights.sum(axis=1) <= 0] = 1.0
        part = np.zeros((stop - start, classes))
        np.add.at(part, (np.repeat(np.arange(stop - start), k), y[order].ravel()), weights.ravel())
        votes[start:stop] = part / weights.sum(axis=1, keepdims=True)
        nearest[start:stop], near_sims[start:stop] = order, sims
        if report is not None:
            report(stop, count)
    has_neighbour = np.bincount(codes)[codes] < count
    return votes, has_neighbour, nearest, near_sims


def check_labels(
    ids: Sequence[str],
    vectors: np.ndarray,
    labels: Sequence[str],
    groups: Sequence[str],
    report: Callable[[int, int], None] | None = None,
) -> LabelCheck:
    """Find the labelled images whose class disagrees with a confident prediction.

    Args:
        ids: the labelled image ids, one per row of ``vectors``.
        vectors: float32 (n, dim) embeddings.
        labels: the class of each image.
        groups: the near-duplicate group of each image (an image alone is its own group).
        report: called as the neighbours are voted with the images done and the total; it may raise to stop.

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
    votes, has_neighbour, nearest, near_sims = neighbour_probabilities(x, y, len(names), groups, report)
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
        if lead >= MIN_LEAD:
            neighbours = tuple(
                (ids[item], labels[item], float(value))
                for item, value in zip(
                    nearest[row, :SHOWN_NEIGHBOURS].tolist(),
                    near_sims[row, :SHOWN_NEIGHBOURS].tolist(),
                    strict=True,
                )
                if np.isfinite(value)
            )
            share = float(probability[row, best])
            suspects.append(Suspect(ids[row], labels[row], names[best], lead, share, neighbours))
    suspects.sort(key=lambda item: (-item.score, item.image_id))
    return LabelCheck(True, int(has_neighbour.sum()), tuple(suspects))
