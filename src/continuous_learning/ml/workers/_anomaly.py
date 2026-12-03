"""The scoring of the patch k-NN anomaly worker (``ano-anomalydino``), NumPy only.

The worker (``anomalydino.py``) turns every image into a grid of L2-normalised DINOv2 patch tokens; this
module does the rest, so it can be tested without torch:

- **Patch score**: the cosine distance of a patch to its nearest patch of the Normal bank (``k`` nearest,
  averaged; ``k = 1`` in the AnomalyDINO paper). The worker computes the similarities in chunks of the bank
  and keeps the best ``k`` of each patch with ``merge_top``.
- **Image score**: the mean of the top 1% patch scores (at least one patch) among the patches the foreground
  mask keeps (``image_score``), the aggregation of the paper.
- **Foreground mask**: the first principal component of the patch tokens of one image, its sign chosen so that
  the border of the image is background, thresholded at zero, then dilated and closed by one patch
  (``foreground_mask``). A defect at the edge of an object is kept by the dilation.
- **Mask ``auto``**: the mask is used only when it looks like an object on the Normal images (``use_mask``):
  on the median Normal image it keeps at least ``CENTRE_KEPT`` of the centre and at most ``KEPT_MAX`` of the
  image. A texture fills the image, so its first component splits it at random and the mask is not used (a
  mask there would hide defects).
"""

import numpy as np

TOP_SHARE = 0.01  # the share of the patches whose mean is the image score
CENTRE_KEPT = 0.9  # the share of the centre the mask of an object keeps on the median Normal image
KEPT_MAX = 0.7  # the largest share of the image the mask of an object keeps on the median Normal image
CENTRE_SPAN = 0.5  # the centre is the middle half of each side
MASK_AUTO = "auto"
MASK_ON = "on"
MASK_OFF = "off"


def merge_top(best: np.ndarray, similarities: np.ndarray, k: int) -> np.ndarray:
    """Keep the ``k`` largest similarities of each patch across two chunks of the bank.

    Args:
        best: float32 ``(P, j)`` with ``j <= k``, the best similarities so far (``(P, 0)`` at the start).
        similarities: float32 ``(P, R)``, the similarities to the next chunk of the bank.
        k: how many to keep.

    Returns:
        float32 ``(P, min(k, j + R))``, the largest values of both, in no particular order.
    """
    joined = np.concatenate([best, similarities], axis=1)
    if joined.shape[1] <= k:
        return joined
    result: np.ndarray = np.partition(joined, joined.shape[1] - k, axis=1)[:, -k:]
    return result


def patch_scores(best: np.ndarray) -> np.ndarray:
    """Turn the best similarities of each patch into its score.

    Args:
        best: float32 ``(P, k)``, the cosine similarities of each patch to its ``k`` nearest bank patches.

    Returns:
        float32 ``(P,)``, the mean cosine distance (``1 - cosine``), clipped at 0.
    """
    result: np.ndarray = np.clip(1.0 - best.mean(axis=1), 0.0, None).astype(np.float32)
    return result


def image_score(scores: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Aggregate patch scores into the score of the image: the mean of its top 1%.

    Args:
        scores: the patch scores, any shape.
        mask: booleans of the same shape, the patches that count (all when None or when it keeps none).

    Returns:
        The mean of the ``ceil(1%)`` largest scores of the kept patches (at least one patch).
    """
    values = scores.reshape(-1)
    if mask is not None and bool(mask.any()):
        values = values[mask.reshape(-1)]
    count = max(1, int(np.ceil(values.size * TOP_SHARE)))
    top = np.partition(values, values.size - count)[-count:]
    return float(top.mean())


def dilate(mask: np.ndarray) -> np.ndarray:
    """Grow a boolean grid by one cell in the eight directions.

    Args:
        mask: booleans ``(h, w)``.

    Returns:
        Booleans ``(h, w)``.
    """
    padded = np.pad(mask, 1, constant_values=False)
    height, width = mask.shape
    result = np.zeros_like(mask)
    for dy in range(3):
        for dx in range(3):
            result |= padded[dy : dy + height, dx : dx + width]
    return result


def erode(mask: np.ndarray) -> np.ndarray:
    """Shrink a boolean grid by one cell in the eight directions (the border counts as kept).

    Args:
        mask: booleans ``(h, w)``.

    Returns:
        Booleans ``(h, w)``.
    """
    return ~dilate(~mask)


def border(shape: tuple[int, int]) -> np.ndarray:
    """Give the outer ring of a grid.

    Args:
        shape: ``(h, w)``.

    Returns:
        Booleans ``(h, w)``, true on the first and last row and column.
    """
    ring = np.zeros(shape, dtype=bool)
    ring[0, :] = ring[-1, :] = ring[:, 0] = ring[:, -1] = True
    return ring


def centre(shape: tuple[int, int]) -> np.ndarray:
    """Give the middle of a grid: the middle ``CENTRE_SPAN`` of each side.

    Args:
        shape: ``(h, w)``.

    Returns:
        Booleans ``(h, w)``.
    """
    height, width = shape
    region = np.zeros(shape, dtype=bool)
    top, left = int(height * (1 - CENTRE_SPAN) / 2), int(width * (1 - CENTRE_SPAN) / 2)
    region[top : max(top + 1, height - top), left : max(left + 1, width - left)] = True
    return region


def foreground_mask(tokens: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Tell the patches of the object from the background with the first principal component of the tokens.

    Args:
        tokens: float32 ``(h * w, dim)``, the patch tokens of one image.
        shape: ``(h, w)``, the patch grid.

    Returns:
        Booleans ``(h, w)``: true on the object (dilated, then closed, by one patch).
    """
    centred = tokens.astype(np.float64) - tokens.mean(axis=0, dtype=np.float64)
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    projection = (centred @ vt[0]).reshape(shape)
    ring = border(shape)
    if float(projection[ring].mean()) > 0.0:  # the border is background: its side of the component is low
        projection = -projection
    mask = projection > 0.0
    return erode(dilate(dilate(mask)))


def mask_shares(mask: np.ndarray) -> tuple[float, float]:
    """Say how much of the centre and of the whole grid a mask keeps.

    Args:
        mask: booleans ``(h, w)``.

    Returns:
        ``(centre kept, image kept)``, both from 0 to 1.
    """
    return float(mask[centre(mask.shape)].mean()), float(mask.mean())


def use_mask(setting: str, shares: list[tuple[float, float]]) -> bool:
    """Decide whether the foreground mask is used, from its shares on the Normal images.

    Args:
        setting: ``auto``, ``on`` or ``off``.
        shares: ``mask_shares`` of each Normal image.

    Returns:
        True when the mask is used: always with ``on``, never with ``off``, and with ``auto`` when the median
        Normal image keeps at least ``CENTRE_KEPT`` of its centre and at most ``KEPT_MAX`` of the image.
    """
    if setting == MASK_ON:
        return True
    if setting == MASK_OFF or not shares:
        return False
    centre_kept = float(np.median([item[0] for item in shares]))
    image_kept = float(np.median([item[1] for item in shares]))
    return centre_kept >= CENTRE_KEPT and image_kept <= KEPT_MAX
