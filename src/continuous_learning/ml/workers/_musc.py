"""The mutual scoring of the MuSc worker (``ano-musc``), NumPy only.

MuSc (Li et al., ICLR 2024) needs no Normal label: an image is scored against the **other images of the
pool**, assuming most of them are normal. A normal patch finds a similar patch in most of the other
images; a defect finds one in few of them. For a patch of an image and every other image of the pool,
``closest`` gives the distance to its nearest patch of that image; the score of the patch is the mean of
the smallest ``share`` of those distances (the images that look most like it). ``image_score`` then takes
the mean of the top 1% patches, as the other anomaly families do. The worker (``musc.py``) turns every
image into rows of L2-normalised features, so a distance is one minus a cosine.
"""

import numpy as np

TOP_SHARE = 0.01  # the share of the patches whose mean is the score of the image


def closest(query: np.ndarray, others: np.ndarray, per_image: int) -> np.ndarray:
    """Give the distance of every patch of ``query`` to its nearest patch in each of the other images.

    Args:
        query: float32 ``(P, D)``, the L2-normalised rows of one image.
        others: float32 ``(J * per_image, D)``, the rows of ``J`` other images, one after the other.
        per_image: the rows of each image (``P``).

    Returns:
        float32 ``(J, P)``: ``1 - max cosine`` of each patch to each other image, clipped at 0.
    """
    similarity = others @ query.T
    best = similarity.reshape(-1, per_image, query.shape[0]).max(axis=1)
    result: np.ndarray = np.clip(1.0 - best, 0.0, None).astype(np.float32)
    return result


def mutual(distances: np.ndarray, share: float) -> np.ndarray:
    """Give the score of every patch: the mean of its smallest distances over the other images.

    Args:
        distances: float32 ``(J, P)``, from ``closest``.
        share: the share of the other images whose distances are averaged (at least one image).

    Returns:
        float32 ``(P,)``.
    """
    count = min(distances.shape[0], max(1, int(np.ceil(share * distances.shape[0]))))
    result: np.ndarray = np.partition(distances, count - 1, axis=0)[:count].mean(axis=0).astype(np.float32)
    return result


def image_score(patches: np.ndarray) -> float:
    """Aggregate the patch scores of an image: the mean of its top 1%, at least one patch.

    Args:
        patches: the patch scores, any shape.

    Returns:
        The score of the image.
    """
    values = patches.reshape(-1)
    count = max(1, int(np.ceil(values.size * TOP_SHARE)))
    return float(np.partition(values, values.size - count)[-count:].mean())


def pool_scores(
    rows: list[np.ndarray], groups: list[str], share: float, targets: list[int] | None = None
) -> list[np.ndarray]:
    """Score the images of a pool against the others.

    Args:
        rows: float32 ``(P, D)`` per image, L2-normalised (the same ``P`` for every image).
        groups: the group of each image; the images of its own group are never compared with it
            (near-duplicates would look like proof that a defect is normal).
        share: the share of the other images averaged (``mutual``).
        targets: the indices of the images to score (all by default).

    Returns:
        One float32 ``(P,)`` score per target. An image with no other image to compare with scores 0.
    """
    per_image = rows[0].shape[0] if rows else 0
    wanted = list(range(len(rows))) if targets is None else targets
    found: list[np.ndarray] = []
    for index in wanted:
        others = [rows[other] for other in range(len(rows)) if groups[other] != groups[index]]
        if not others:
            found.append(np.zeros(per_image, dtype=np.float32))
            continue
        found.append(mutual(closest(rows[index], np.concatenate(others), per_image), share))
    return found
