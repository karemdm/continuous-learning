"""Simulated clicks for ``bench``: how many clicks click-to-segment needs to reach an IoU on a known mask.

The protocol of the interactive segmentation papers (NoC, "number of clicks"): the first click is a positive
in the middle of the object; each next click goes in the middle of the largest error region of the mask the
decoder returned (a positive where the object was missed, a negative where the mask spills over), until the
IoU with the reference reaches the target or the clicks run out. "The middle" of a region is its pixel
farthest from the edge of the region, found by eroding it until one more erosion would empty it.

The functions use NumPy and Pillow only, so they run (and are tested) without torch.
"""

from collections.abc import Callable

import numpy as np
from PIL import Image, ImageFilter

DEFAULT_TARGET = 0.9
DEFAULT_MAX_CLICKS = 20
WORK_SIDE = 256  # the error regions are found on a copy of at most this side: fast and precise enough
ERODE = ImageFilter.MinFilter(3)

# the points (P, 3) as (x, y, label) in pixels of the image -> the boolean mask (H, W) the decoder returns
Decoder = Callable[[np.ndarray], np.ndarray]


def iou(mask: np.ndarray, reference: np.ndarray) -> float:
    """Measure the overlap of two masks.

    Args:
        mask: boolean ``(H, W)``.
        reference: boolean ``(H, W)``.

    Returns:
        Intersection over union; 1.0 when both are empty.
    """
    union = int(np.logical_or(mask, reference).sum())
    if union == 0:
        return 1.0
    return int(np.logical_and(mask, reference).sum()) / union


def middle(region: np.ndarray) -> tuple[int, int] | None:
    """Find the pixel of a region farthest from its edge.

    Args:
        region: boolean ``(h, w)``.

    Returns:
        ``(row, column)``, or None when the region is empty.
    """
    if not region.any():
        return None
    image = Image.fromarray(region.astype(np.uint8) * 255)
    while True:
        smaller = image.filter(ERODE)
        if not np.asarray(smaller).any():
            break
        image = smaller
    rows, columns = np.nonzero(np.asarray(image))
    centre_row, centre_column = rows.mean(), columns.mean()
    nearest = int(np.argmin((rows - centre_row) ** 2 + (columns - centre_column) ** 2))
    return int(rows[nearest]), int(columns[nearest])


def shrink(mask: np.ndarray, side: int = WORK_SIDE) -> np.ndarray:
    """Give a copy of a mask whose longer side is at most ``side`` (nearest neighbour).

    Args:
        mask: boolean ``(H, W)``.
        side: the longest side kept.

    Returns:
        Boolean ``(h, w)``.
    """
    height, width = mask.shape
    scale = min(1.0, side / max(height, width))
    if scale == 1.0:
        return mask
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    image = Image.fromarray(mask.astype(np.uint8) * 255).resize(size, Image.Resampling.NEAREST)
    return np.asarray(image) > 0


def next_click(mask: np.ndarray, reference: np.ndarray) -> tuple[float, float, int] | None:
    """Place the next click: in the middle of the largest error, positive on a miss and negative on a spill.

    Args:
        mask: boolean ``(H, W)``, the mask now (all False before the first click).
        reference: boolean ``(H, W)``, the mask wanted.

    Returns:
        ``(x, y, label)`` in pixels of the image (label 1 positive, 0 negative), or None when there is no
        error.
    """
    small_mask, small_reference = shrink(mask), shrink(reference)
    missed = np.logical_and(small_reference, ~small_mask)
    spilled = np.logical_and(small_mask, ~small_reference)
    region, label = (missed, 1) if missed.sum() >= spilled.sum() else (spilled, 0)
    found = middle(region)
    if found is None:
        return None
    row, column = found
    scale_y = reference.shape[0] / small_reference.shape[0]
    scale_x = reference.shape[1] / small_reference.shape[1]
    return (column + 0.5) * scale_x, (row + 0.5) * scale_y, label


def clicks_to_reach(
    decoder: Decoder,
    reference: np.ndarray,
    target: float = DEFAULT_TARGET,
    max_clicks: int = DEFAULT_MAX_CLICKS,
) -> tuple[int | None, float]:
    """Click until the decoded mask reaches the target IoU.

    Args:
        decoder: turns the clicks so far into a mask.
        reference: boolean ``(H, W)``, the mask wanted (not empty).
        target: the IoU to reach.
        max_clicks: the most clicks tried.

    Returns:
        The clicks it took (None when the target was not reached) and the best IoU seen.

    Raises:
        ValueError: if the reference is empty.
    """
    if not reference.any():
        raise ValueError("the reference mask is empty")
    mask = np.zeros_like(reference, dtype=bool)
    points: list[tuple[float, float, int]] = []
    best = 0.0
    for count in range(1, max_clicks + 1):
        click = next_click(mask, reference)
        if click is None:
            return count - 1, 1.0
        points.append(click)
        mask = decoder(np.asarray(points, dtype=np.float32))
        best = max(best, iou(mask, reference))
        if best >= target:
            return count, best
    return None, best
