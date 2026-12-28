"""Clusters of the similarity map: k-means on the reduced embeddings, k chosen by a silhouette score or given.

The clusters are computed on the high-dimensional (PCA) vectors, not on the 2D points, so they are real
groups of alike images and not artefacts of the picture. The number of clusters is the one between
``K_MIN`` and ``K_MAX`` with the best mean silhouette on a sample of at most ``SAMPLE`` images. k-means keeps
the best of ``STARTS`` starts; the starts and the sample are seeded, so the same images give the same
clusters. HDBSCAN and agglomerative (Ward) come from scikit-learn in a worker of the ML Python
(``ml/workers/curation_cluster.py``); ``join_noise`` turns its labels into clusters here.
"""

import numpy as np

K_MIN = 4
K_MAX = 30
SAMPLE = 800
ITERATIONS = 30
STARTS = 10  # starts of k-means; the one with the lowest inertia is kept
SEED = 0


def squared_distances(x: np.ndarray, centres: np.ndarray, squares: np.ndarray | None = None) -> np.ndarray:
    """Give the squared distance of every point to every centre.

    Args:
        x: ``(n, dim)``.
        centres: ``(k, dim)``.
        squares: ``(x**2).sum(axis=1)`` when the caller has it already (k-means asks for it many times).

    Returns:
        ``(n, k)``.
    """
    own = (x**2).sum(axis=1) if squares is None else squares
    return np.asarray(own[:, None] - 2.0 * x @ centres.T + (centres**2).sum(axis=1)[None, :])


def means_by_cluster(x: np.ndarray, assigned: np.ndarray, middle: np.ndarray) -> None:
    """Move each centre to the mean of its points (a centre with no point stays where it is).

    The result is ``x[assigned == number].mean(axis=0)`` for each centre, to the last rounding.

    Args:
        x: ``(n, dim)`` float64.
        assigned: the cluster of each point.
        middle: ``(k, dim)`` the centres; changed in place.
    """
    order = np.argsort(assigned, kind="stable")
    sizes = np.bincount(assigned, minlength=len(middle))
    filled = np.flatnonzero(sizes)
    firsts = (np.cumsum(sizes) - sizes)[filled]
    middle[filled] = np.add.reduceat(x[order], firsts, axis=0) / sizes[filled][:, None]


def kmeans_start(
    x: np.ndarray, k: int, rng: np.random.Generator, squares: np.ndarray | None = None
) -> tuple[np.ndarray, float]:
    """Run one start of k-means (k-means++ start, Lloyd steps).

    Args:
        x: ``(n, dim)`` float64.
        k: the number of clusters, at most ``n``.
        rng: the seeded generator.
        squares: ``(x**2).sum(axis=1)``, made here when not given.

    Returns:
        The cluster of each point, ``(n,)`` ints in ``0..k-1``, and the inertia (the sum of the squared
        distances of the points to their centre).
    """
    squares = (x**2).sum(axis=1) if squares is None else squares
    centres = [x[rng.integers(len(x))]]
    nearest = np.full(len(x), np.inf)
    for _ in range(1, k):
        # the distance to the nearest centre so far: only the newest centre can bring it down
        newest = squared_distances(x, centres[-1][None, :], squares)[:, 0]
        nearest = np.minimum(nearest, np.maximum(newest, 0.0))
        total = nearest.sum()
        index = rng.choice(len(x), p=nearest / total) if total > 0 else rng.integers(len(x))
        centres.append(x[index])
    middle = np.array(centres)
    assigned = np.zeros(len(x), dtype=np.int64)
    for step in range(ITERATIONS):
        found = squared_distances(x, middle, squares).argmin(axis=1)
        if step and np.array_equal(found, assigned):
            break
        assigned = found
        means_by_cluster(x, assigned, middle)
    distances = np.maximum(squared_distances(x, middle, squares), 0.0)
    return assigned, float(distances[np.arange(len(x)), assigned].sum())


def kmeans(x: np.ndarray, k: int, seed: int = SEED, starts: int = STARTS) -> np.ndarray:
    """Cluster points with k-means, keeping the best of several starts (the lowest inertia).

    One start can merge two groups and split another depending on where it begins; the best of ``STARTS``
    follows the groups the points show and hardly depends on the seed.

    Args:
        x: ``(n, dim)`` float64.
        k: the number of clusters, at most ``n``.
        seed: the seed of the starts.
        starts: how many starts to try.

    Returns:
        The cluster of each point, ``(n,)`` ints in ``0..k-1``.
    """
    rng = np.random.default_rng(seed)
    squares = (x**2).sum(axis=1)
    best, lowest = np.zeros(len(x), dtype=np.int64), np.inf
    for _ in range(max(starts, 1)):
        assigned, inertia = kmeans_start(x, k, rng, squares)
        if inertia < lowest:
            best, lowest = assigned, inertia
    return best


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
    member = (assigned[:, None] == labels[None, :]).astype(np.float64)  # (m, clusters)
    sizes = member.sum(axis=0)
    sums = distance @ member  # the distance of each point to the members of each cluster
    index = np.searchsorted(labels, assigned)
    rows = np.arange(len(x))
    alone = sizes[index] <= 1  # a point alone in its cluster scores 0
    inside = sums[rows, index] / np.maximum(sizes[index] - 1, 1)
    means = sums / sizes[None, :]
    means[rows, index] = np.inf
    outside = means.min(axis=1)
    scores = np.where(alone, 0.0, (outside - inside) / np.maximum(np.maximum(inside, outside), 1e-12))
    return float(np.mean(scores))


def biggest_first(assigned: np.ndarray) -> np.ndarray:
    """Number the clusters from 0, the biggest first (a tie keeps the order of the old numbers).

    Args:
        assigned: the cluster of each point, ints from 0.

    Returns:
        The same clusters, numbered again.
    """
    order = np.argsort(-np.bincount(assigned), kind="stable")
    rename = np.empty(len(order), dtype=np.int64)
    rename[order] = np.arange(len(order))
    return np.asarray(rename[assigned])


def join_noise(x: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Give each point left as noise (label -1) the cluster of the nearest centre, then number the clusters.

    Args:
        x: ``(n, dim)`` reduced embeddings.
        labels: the label of each point, -1 for noise (HDBSCAN).

    Returns:
        The cluster of each point, biggest first; all zeros when every point is noise.
    """
    labels = np.asarray(labels, dtype=np.int64)
    found = np.unique(labels[labels >= 0])
    if len(found) == 0:
        return np.zeros(len(labels), dtype=np.int64)
    data = np.asarray(x, dtype=np.float64)
    centres = np.array([data[labels == number].mean(axis=0) for number in found])
    dense = np.searchsorted(found, np.where(labels >= 0, labels, found[0]))
    noise = labels < 0
    if noise.any():
        dense[noise] = squared_distances(data[noise], centres).argmin(axis=1)
    return biggest_first(dense)


def cluster(x: np.ndarray, k: int | None = None) -> np.ndarray:
    """Cluster points with k-means, with the number of clusters asked for or chosen by silhouette.

    Args:
        x: ``(n, dim)`` reduced embeddings.
        k: the number of clusters (at most half the points), or None to choose it between ``K_MIN`` and
            ``K_MAX`` by the best mean silhouette.

    Returns:
        The cluster of each point (``(n,)`` ints from 0, the biggest cluster first); all zeros when there are
        fewer than ``2 * K_MIN`` points.
    """
    data = np.asarray(x, dtype=np.float64)
    if len(data) < 2 * K_MIN:
        return np.zeros(len(data), dtype=np.int64)
    if k is not None:
        return biggest_first(kmeans(data, max(2, min(k, len(data) // 2))))
    sample = np.random.default_rng(SEED).permutation(len(data))[:SAMPLE]
    # a big set chooses k on the sample alone and clusters everything once with it: the choice would otherwise
    # cost a full k-means of every k, which is minutes for tens of thousands of images
    small = len(data) <= SAMPLE
    pool, scored = (data, sample) if small else (data[sample], np.arange(len(sample)))
    best: tuple[float, int, np.ndarray] | None = None
    for count in range(K_MIN, min(K_MAX, len(data) // 2) + 1):
        assigned = kmeans(pool, count)
        score = silhouette(pool[scored], assigned[scored])
        if best is None or score > best[0] + 1e-12:
            best = (score, count, assigned)
    assert best is not None
    return biggest_first(best[2] if small else kmeans(data, best[1]))
