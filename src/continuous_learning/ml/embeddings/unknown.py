"""What the model does not know: clusters of "Don't know" and batches that look different (NumPy only).

An image is "Don't know" when it is far from every example (``ml/embeddings/heads.py``). Many of them can be
alike, and that says something a list cannot: *14 images alike and unlike everything else: maybe a new class?*
This module groups them and, apart, compares each import batch (the folder an image came from) with the
others by its share of "Don't know" images, so a new camera, lighting or product shows up as "This batch
looks different".

**Clusters.** Leader clustering on the cosine of the L2-normalised embeddings: the image with most
neighbours above the threshold leads a cluster with those neighbours, then the next densest of the rest,
and so on. The threshold is not a fixed number (the backbones differ): it is the lower quartile of the
cosine between each image and its nearest other "Don't know" image, kept between ``MIN_THRESHOLD`` and
``MAX_THRESHOLD``. Only clusters of at least ``MIN_CLUSTER`` images are offered; the others stay in the
list of "Don't know" as they were. Nothing is labelled here: a person chooses *Create class*, *Merge into
a class* or *Ignore*.

**Batches.** A batch *looks different* when it has at least ``MIN_BATCH`` suggested images and its share
of "Don't know" is at least ``DIFFERENT_MARGIN`` above the share of every other batch together (a project
with one batch has no baseline and no alert). The shares are counts of images, never a score of the
model.
"""

import hashlib
from collections import Counter
from collections.abc import Iterable, Sequence

import numpy as np

from continuous_learning.core.storage import JsonObject

MIN_CLUSTER = 5  # images a cluster needs to be offered
MIN_THRESHOLD = 0.5  # the cosine below which two images are never "alike"
MAX_THRESHOLD = 0.95  # the cosine of near-duplicates (``ml/core/groups.py``)
QUARTILE = 25.0  # the percentile of the nearest-neighbour cosine that sets the threshold
CHUNK = 1024  # rows of a similarity matrix computed at a time
MAX_IMAGES = 3000  # "Don't know" images that are clustered (the cost is the square of this)
MIN_BATCH = 10  # suggested images a batch needs to be compared
DIFFERENT_MARGIN = 0.2  # how much more "Don't know" than the other batches makes a batch look different


def nearest_cosine(vectors: np.ndarray, chunk: int = CHUNK) -> np.ndarray:
    """Give, for each row, the cosine to its nearest other row.

    Args:
        vectors: float32 ``(n, dim)`` L2-normalised embeddings, ``n >= 2``.
        chunk: rows compared at a time.

    Returns:
        ``(n,)`` best cosine to another row.
    """
    best = np.full(len(vectors), -1.0, dtype=np.float32)
    for start in range(0, len(vectors), chunk):
        similarity = vectors[start : start + chunk] @ vectors.T
        rows = np.arange(similarity.shape[0])
        similarity[rows, start + rows] = -1.0
        best[start : start + chunk] = similarity.max(axis=1)
    return best


def cluster_threshold(vectors: np.ndarray) -> float:
    """Choose the cosine at which two "Don't know" images are alike.

    Args:
        vectors: float32 ``(n, dim)`` L2-normalised embeddings.

    Returns:
        The lower quartile of the nearest-neighbour cosine, between ``MIN_THRESHOLD`` and ``MAX_THRESHOLD``.
    """
    if len(vectors) < 2:
        return MAX_THRESHOLD
    value = float(np.percentile(nearest_cosine(vectors), QUARTILE))
    return min(MAX_THRESHOLD, max(MIN_THRESHOLD, value))


def cluster_unknown(ids: Sequence[str], vectors: np.ndarray, minimum: int = MIN_CLUSTER) -> list[list[str]]:
    """Group "Don't know" images that are alike.

    Args:
        ids: the image ids, one per row (only the first ``MAX_IMAGES`` are clustered).
        vectors: float32 ``(n, dim)`` L2-normalised embeddings.
        minimum: the fewest images a cluster needs.

    Returns:
        The clusters, biggest first (a tie by the smallest image id), each with its ids sorted; the images
        left in no cluster of at least ``minimum`` are not listed.

    Raises:
        ValueError: if the shapes do not match.
    """
    if vectors.shape[0] != len(ids):
        raise ValueError(f"{vectors.shape[0]} vectors for {len(ids)} ids")
    ids, vectors = ids[:MAX_IMAGES], vectors[:MAX_IMAGES]
    if len(ids) < minimum:
        return []
    matrix = np.asarray(vectors, dtype=np.float32)
    alike = (matrix @ matrix.T) >= cluster_threshold(matrix)
    free = np.ones(len(ids), dtype=bool)
    clusters: list[list[str]] = []
    while free.any():
        counts = (alike & free[None, :]).sum(axis=1)
        counts[~free] = -1
        leader = int(counts.argmax())
        members = np.flatnonzero(alike[leader] & free)
        free[members] = False
        if len(members) >= minimum:
            clusters.append(sorted(ids[int(row)] for row in members))
    return sorted(clusters, key=lambda cluster: (-len(cluster), cluster[0]))


def cluster_id(members: Iterable[str]) -> str:
    """Give a cluster a name that depends only on its images.

    Args:
        members: the image ids of the cluster.

    Returns:
        Ten hex digits.
    """
    return hashlib.sha1("\n".join(sorted(members)).encode()).hexdigest()[:10]  # noqa: S324 - a name, not a secret


def batch_shares(batches: Sequence[str], unknown: Sequence[bool]) -> list[JsonObject]:
    """Count the "Don't know" images of each import batch and flag the ones that look different.

    Args:
        batches: the batch of each suggested image (its import folder).
        unknown: whether that image is "Don't know", in the same order.

    Returns:
        One item per batch, biggest first: ``{batch, images, unknown, share, others, different}``;
        ``others`` is the share of every other batch together (None for a project with one batch) and
        ``different`` follows ``MIN_BATCH`` and ``DIFFERENT_MARGIN``.

    Raises:
        ValueError: if the lengths differ.
    """
    if len(batches) != len(unknown):
        raise ValueError("one flag per image")
    total: Counter[str] = Counter(batches)
    dont_know: Counter[str] = Counter(batch for batch, flag in zip(batches, unknown, strict=True) if flag)
    all_images, all_unknown = sum(total.values()), sum(dont_know.values())
    items: list[JsonObject] = []
    for batch, images in sorted(total.items(), key=lambda pair: (-pair[1], pair[0])):
        rest = all_images - images
        others = None if rest == 0 else (all_unknown - dont_know[batch]) / rest
        share = dont_know[batch] / images
        items.append(
            {
                "batch": batch,
                "images": images,
                "unknown": dont_know[batch],
                "share": share,
                "others": others,
                "different": others is not None
                and images >= MIN_BATCH
                and share >= others + DIFFERENT_MARGIN,
            }
        )
    return items
