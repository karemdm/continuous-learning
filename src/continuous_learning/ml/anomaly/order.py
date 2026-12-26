"""The "Most useful first" order of the anomaly type (NumPy only).

A learning of the anomaly type orders the images nobody labelled (the images kept to measure are never
candidates nor examples: the blind rule) with ``ranking.most_useful_order`` as it is, fed with:

- **closeness to the threshold** as the margin: ``|score - t| / (t - m)`` (``t`` the threshold, ``m`` the
  median leave-one-out score of the Normal images), so the images the version is least sure about come first
  (reason ``unsure``);
- **looks new**: an image whose global DINOv2 embedding is farther from every Normal image than the Normal
  images are from each other (the ``DISTANCE_QUANTILE`` of their nearest-neighbour distances times
  ``DISTANCE_HEADROOM``, the rule of "Don't know" in classification) is ranked first with the reason
  ``looks_new``; it needs ``DONT_KNOW_FROM`` Normal images;
- **variety**: the blocks are picked farthest-first on the global embeddings from the labelled images, so one
  block does not spend its labels on look-alikes (reason ``variety``).

Without a threshold (fewer than ``MIN_NORMAL`` Normal images) there is no score to be unsure about: the order
is farthest-first from the labelled images (the cold start of ``ml/embeddings/ranking.py``), every reason
``variety``. The global embeddings are the class tokens the worker writes with the patch scores (``predict``
and ``fit``).

Measured offline by ``tools/eval/anomaly/order.py`` against a random order (``docs/models/anomaly.md``).
"""

from collections.abc import Sequence

import numpy as np

from continuous_learning.labeling.classes.review import DONT_KNOW
from continuous_learning.ml.anomaly.anomaly import Threshold
from continuous_learning.ml.embeddings.heads import DISTANCE_HEADROOM, DISTANCE_QUANTILE, DONT_KNOW_FROM
from continuous_learning.ml.embeddings.ranking import (
    POOL,
    SPREAD_LIMIT,
    VARIETY,
    most_useful_order,
    nearest_distance,
    spread_order,
)


def looks_new_limit(normal_vectors: np.ndarray) -> float | None:
    """Give the distance to the nearest Normal image beyond which an image looks new.

    Args:
        normal_vectors: float32 ``(n, dim)`` L2-normalised global embeddings of the Normal images.

    Returns:
        The ``DISTANCE_QUANTILE`` of the cosine distance of each to its nearest other Normal image, times
        ``DISTANCE_HEADROOM``; None below ``DONT_KNOW_FROM`` Normal images.
    """
    if len(normal_vectors) < DONT_KNOW_FROM:
        return None
    data = np.asarray(normal_vectors, dtype=np.float32)
    similarities = (data @ data.T).astype(np.float64)
    np.fill_diagonal(similarities, -np.inf)
    distances = 1.0 - similarities.max(axis=1)
    return float(np.quantile(distances, DISTANCE_QUANTILE)) * DISTANCE_HEADROOM


def closeness(scores: np.ndarray, threshold: Threshold) -> np.ndarray:
    """Give how far each image score is from the threshold, in units of ``t - m``.

    Args:
        scores: the image scores.
        threshold: the threshold of the version (with a value).

    Returns:
        ``|score - t| / (t - m)``, or ``|score - t|`` when ``t`` is not above ``m``.

    Raises:
        ValueError: if the threshold has no value.
    """
    if threshold.value is None:
        raise ValueError("no threshold")
    values = np.abs(np.asarray(scores, dtype=np.float64) - threshold.value)
    if threshold.median is not None and threshold.value > threshold.median:
        return np.asarray(values / (threshold.value - threshold.median))
    return values


def anomaly_order(
    ids: Sequence[str],
    vectors: np.ndarray,
    scores: np.ndarray,
    levels: Sequence[str],
    threshold: Threshold,
    normal_vectors: np.ndarray,
    support_vectors: np.ndarray,
    groups: Sequence[str],
    *,
    pool: int = POOL,
    limit: int = SPREAD_LIMIT,
) -> list[tuple[str, str | None]]:
    """Order the images nobody labelled (and not kept to measure), most useful first.

    Args:
        ids: the candidate images.
        vectors: float32 ``(n, dim)`` L2-normalised global embeddings of the candidates.
        scores: the image score of each candidate.
        levels: the level of the suggestion of each candidate (``likely`` or ``uncertain``; ignored without a
            threshold).
        threshold: the threshold of the version.
        normal_vectors: the global embeddings of the images labelled Normal.
        support_vectors: the global embeddings of every labelled image (Normal and defect).
        groups: the near-duplicate group of each candidate.
        pool: candidates each block is picked from (``ranking.pool_of`` of the round).
        limit: images ordered with spread; the rest follows the ranking alone.

    Returns:
        ``(image id, reason)``, most useful first; reasons ``unsure``, ``looks_new``, ``variety`` or None.

    Raises:
        ValueError: if the lengths differ.
    """
    count = len(ids)
    if len(vectors) != count or len(scores) != count or len(groups) != count:
        raise ValueError("one vector, score and group per image")
    if not count:
        return []
    data = np.asarray(vectors, dtype=np.float32)
    support = np.asarray(support_vectors, dtype=np.float32).reshape(-1, data.shape[1])
    if threshold.value is None:
        rows = spread_order(data, support, limit=count)
        return [(ids[int(row)], VARIETY) for row in rows]
    if len(levels) != count:
        raise ValueError("one level per image")
    ranked = list(levels)
    limit_new = looks_new_limit(np.asarray(normal_vectors, dtype=np.float32).reshape(-1, data.shape[1]))
    if limit_new is not None:
        far = nearest_distance(data, np.asarray(normal_vectors, dtype=np.float32)) > limit_new
        ranked = [DONT_KNOW if flag else level for flag, level in zip(far, ranked, strict=True)]
    order = most_useful_order(
        data, support, closeness(scores, threshold), ranked, list(groups), pool=pool, limit=limit
    )
    return [(ids[int(row)], reason) for row, reason in zip(order.rows, order.reasons, strict=True)]
