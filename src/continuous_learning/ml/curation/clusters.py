"""Clusters of the similarity map: k-means on the reduced embeddings, k chosen by a silhouette score.

The clusters are computed on the high-dimensional (PCA) vectors, not on the 2D points, so they are real
groups of alike images and not artefacts of the picture. The number of clusters is the one between
``K_MIN`` and ``K_MAX`` with the best mean silhouette on a sample of at most ``SAMPLE`` images; the start of
k-means and the sample are seeded, so the same images give the same clusters.
"""

import numpy as np

K_MIN = 4
K_MAX = 30
SAMPLE = 800
ITERATIONS = 30
SEED = 0


def squared_distances(x: np.ndarray, centres: np.ndarray) -> np.ndarray:
    """Give the squared distance of every point to every centre.

    Args:
        x: ``(n, dim)``.
        centres: ``(k, dim)``.

    Returns:
        ``(n, k)``.
    """
    return np.asarray((x**2).sum(axis=1)[:, None] - 2.0 * x @ centres.T + (centres**2).sum(axis=1)[None, :])


def kmeans(x: np.ndarray, k: int, seed: int = SEED) -> np.ndarray:
    """Cluster points with k-means (k-means++ start, Lloyd steps).

    Args:
        x: ``(n, dim)`` float64.
        k: the number of clusters, at most ``n``.
        seed: the seed of the start.

    Returns:
        The cluster of each point, ``(n,)`` ints in ``0..k-1``.
    """
    rng = np.random.default_rng(seed)
    centres = [x[rng.integers(len(x))]]
    for _ in range(1, k):
        nearest = np.maximum(squared_distances(x, np.array(centres)).min(axis=1), 0.0)
        total = nearest.sum()
        index = rng.choice(len(x), p=nearest / total) if total > 0 else rng.integers(len(x))
        centres.append(x[index])
    middle = np.array(centres)
    assigned = np.zeros(len(x), dtype=np.int64)
    for step in range(ITERATIONS):
        found = squared_distances(x, middle).argmin(axis=1)
        if step and np.array_equal(found, assigned):
            break
        assigned = found
        for number in range(k):
            members = x[assigned == number]
            if len(members):
                middle[number] = members.mean(axis=0)
    return assigned


def silhouette(x: np.ndarray, assigned: np.ndarray) -> float:
    """Give the mean silhouette of a clustering.

    Args:
        x: ``(m, dim)`` float64 (a sample).
        assigned: the cluster of each point.

    Returns:
        The mean silhouette, -1 to 1 (0 when there are fewer than two non-empty clusters).
    """
    labels = np.unique(assigned)
    if len(labels) < 2:
        return 0.0
    distance = np.sqrt(np.maximum(squared_distances(x, x), 0.0))
    scores = []
    for index in range(len(x)):
        own = assigned == assigned[index]
        own[index] = False
        inside = distance[index, own].mean() if own.any() else 0.0
        outside = min(
            distance[index, assigned == other].mean() for other in labels if other != assigned[index]
        )
        scores.append((outside - inside) / max(inside, outside, 1e-12) if own.any() else 0.0)
    return float(np.mean(scores))


def cluster(x: np.ndarray) -> np.ndarray:
    """Cluster points, choosing the number of clusters by silhouette.

    Args:
        x: ``(n, dim)`` reduced embeddings.

    Returns:
        The cluster of each point (``(n,)`` ints from 0, the biggest cluster first); all zeros when there are
        fewer than ``2 * K_MIN`` points.
    """
    data = np.asarray(x, dtype=np.float64)
    if len(data) < 2 * K_MIN:
        return np.zeros(len(data), dtype=np.int64)
    sample = np.random.default_rng(SEED).permutation(len(data))[:SAMPLE]
    best: tuple[float, np.ndarray] | None = None
    for k in range(K_MIN, min(K_MAX, len(data) // 2) + 1):
        assigned = kmeans(data, k)
        score = silhouette(data[sample], assigned[sample])
        if best is None or score > best[0] + 1e-12:
            best = (score, assigned)
    assert best is not None
    order = np.argsort(-np.bincount(best[1]), kind="stable")
    rename = np.empty(len(order), dtype=np.int64)
    rename[order] = np.arange(len(order))
    return np.asarray(rename[best[1]])
