"""Automatic masks from a grid of prompts, in NumPy: what the matching families ask of SAM 2.1.

A decoder (``workers/sam.py``) turns a batch of single-point prompts on a cached image embedding into low
resolution mask logits and one predicted IoU per mask. This module does the rest, in the order of the SAM
automatic generator:

1. **Grid.** ``points_per_side`` x ``points_per_side`` points at the centres of a regular grid over the image.
2. **Decode** in chunks (memory stays bounded for 1024 points) with the three masks of each point.
3. **Filter**: the predicted IoU, and the **stability score** (how much the mask changes when the threshold of
   its logits moves by one unit; a mask that is the same at both is stable).
4. **Non-maximum suppression** on the masks themselves, best predicted IoU first, so that one object is not
   returned three times.
5. **Upscale** only the kept masks from the low resolution logits to the size of the image, or, with
   ``max_side``, to a working size whose longer side is at most that: the boxes are then scaled to the image,
   so a 5120 px image costs no more than a 1024 px one when only the boxes and the pooled tokens are needed.

The low resolution of the logits (256 for SAM 2.1) is square and covers the whole image, because SAM 2.1
squashes the image to 1024 x 1024 (``preprocessing.resize: squash``); mapping back is a plain resize. The
functions use NumPy and Pillow only, so they run (and are tested) without torch.
"""

from collections.abc import Callable
from typing import Any

import numpy as np
from PIL import Image

DEFAULT_POINTS_PER_SIDE = 32
DEFAULT_IOU_THRESHOLD = 0.8
DEFAULT_STABILITY_THRESHOLD = 0.95
DEFAULT_NMS_IOU = 0.7
DEFAULT_CHUNK = 16  # points decoded at once
MAX_CANDIDATES = 1000  # masks that survive the filters and enter the suppression
STABILITY_OFFSET = 1.0  # logit units either side of the mask threshold
WORK_SIDE = 1024  # the longer side of masks that only give a box and pooled tokens (the input of SAM 2.1)

# points, low resolution logits (N, K, h, w) and predicted IoU (N, K) of the K masks of each point
DecodePoints = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]


def grid_points(per_side: int, height: int, width: int) -> np.ndarray:
    """Place a regular grid of points over an image.

    Args:
        per_side: points along each side.
        height: image height in pixels.
        width: image width in pixels.

    Returns:
        float32 ``(per_side * per_side, 2)`` as ``(x, y)`` in pixels, at the centres of the cells, row by row.

    Raises:
        ValueError: if ``per_side`` is not positive.
    """
    if per_side < 1:
        raise ValueError("points_per_side must be positive")
    offsets = (np.arange(per_side, dtype=np.float32) + 0.5) / per_side
    xs, ys = np.meshgrid(offsets * width, offsets * height)
    return np.stack([xs.ravel(), ys.ravel()], axis=1).astype(np.float32)


def stability_score(
    logits: np.ndarray, threshold: float = 0.0, offset: float = STABILITY_OFFSET
) -> np.ndarray:
    """Measure how stable masks are when their threshold moves.

    Args:
        logits: ``(N, h, w)`` mask logits.
        threshold: the logit value that separates mask from background.
        offset: the move either side of the threshold.

    Returns:
        float32 ``(N,)``: pixels above ``threshold + offset`` over pixels above ``threshold - offset``
        (1.0 for a mask with no pixel in either).
    """
    inner = (logits > threshold + offset).sum(axis=(1, 2)).astype(np.float32)
    outer = (logits > threshold - offset).sum(axis=(1, 2)).astype(np.float32)
    return np.where(outer > 0, inner / np.maximum(outer, 1.0), 1.0).astype(np.float32)


def mask_box(mask: np.ndarray) -> list[int]:
    """Give the bounding box of a mask.

    Args:
        mask: boolean ``(H, W)``.

    Returns:
        ``[x0, y0, x1, y1]`` with x1 and y1 exclusive; zeros for an empty mask.
    """
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    if rows.size == 0 or cols.size == 0:
        return [0, 0, 0, 0]
    return [int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1]


def working_size(height: int, width: int, max_side: int | None) -> tuple[int, int]:
    """Give the size of the masks of an image: the image itself, or shrunk so its longer side is ``max_side``.

    Args:
        height: image height.
        width: image width.
        max_side: the longest side of a mask, or None for the size of the image.

    Returns:
        ``(height, width)`` of the masks, never larger than the image.
    """
    if max_side is None or max(height, width) <= max_side:
        return height, width
    scale = max_side / max(height, width)
    return max(1, round(height * scale)), max(1, round(width * scale))


def scaled_box(box: list[int], mask_size: tuple[int, int], size: tuple[int, int]) -> list[int]:
    """Scale a box of a mask to the image, outward so the object stays inside.

    Args:
        box: ``[x0, y0, x1, y1]`` in mask pixels, x1 and y1 exclusive.
        mask_size: ``(height, width)`` of the mask.
        size: ``(height, width)`` of the image.

    Returns:
        The box in image pixels, within the image.
    """
    sy, sx = size[0] / mask_size[0], size[1] / mask_size[1]
    return [
        int(np.floor(box[0] * sx)),
        int(np.floor(box[1] * sy)),
        min(size[1], int(np.ceil(box[2] * sx))),
        min(size[0], int(np.ceil(box[3] * sy))),
    ]


def upscale(logits: np.ndarray, height: int, width: int, threshold: float = 0.0) -> np.ndarray:
    """Resize low resolution logits to the image and threshold them.

    Args:
        logits: ``(h, w)`` float logits that cover the whole image.
        height: image height.
        width: image width.
        threshold: the logit value that separates mask from background.

    Returns:
        Boolean ``(height, width)``.
    """
    image = Image.fromarray(np.ascontiguousarray(logits, dtype=np.float32), mode="F")
    resized = image.resize((width, height), Image.Resampling.BILINEAR)
    return np.asarray(resized) > threshold


def suppress(masks: np.ndarray, scores: np.ndarray, max_iou: float) -> list[int]:
    """Drop the masks that overlap a better one too much.

    Args:
        masks: boolean ``(N, h, w)``.
        scores: ``(N,)`` the higher the better.
        max_iou: a mask whose IoU with a kept one exceeds this is dropped.

    Returns:
        The indices kept, best first (ties go to the lower index, so the result is the same on every run).
    """
    flat = masks.reshape(masks.shape[0], -1).astype(np.float32)
    areas = flat.sum(axis=1)
    kept: list[int] = []
    for index in sorted(range(masks.shape[0]), key=lambda item: (-float(scores[item]), item)):
        if kept:
            inter = flat[kept] @ flat[index]
            union = areas[kept] + areas[index] - inter
            overlap = np.where(union > 0, inter / np.maximum(union, 1.0), 0.0)
            if float(overlap.max()) > max_iou:
                continue
        kept.append(index)
    return kept


def generate(
    decode_points: DecodePoints,
    height: int,
    width: int,
    points_per_side: int = DEFAULT_POINTS_PER_SIDE,
    iou_threshold: float = DEFAULT_IOU_THRESHOLD,
    stability_threshold: float = DEFAULT_STABILITY_THRESHOLD,
    nms_iou: float = DEFAULT_NMS_IOU,
    chunk: int = DEFAULT_CHUNK,
    cancelled: Callable[[], bool] = lambda: False,
    progress: Callable[[int, int], None] = lambda done, total: None,
    max_side: int | None = None,
) -> dict[str, Any]:
    """Generate the masks of an image from a grid of points.

    Args:
        decode_points: ``(N, 2)`` points in pixels -> logits ``(N, K, h, w)`` and IoU ``(N, K)``.
        height: image height.
        width: image width.
        points_per_side: points along each side of the grid.
        iou_threshold: masks whose predicted IoU is lower are dropped.
        stability_threshold: masks whose stability score is lower are dropped.
        nms_iou: the mask IoU above which the worse of two masks is dropped.
        chunk: points decoded at once.
        cancelled: tells whether to stop (the masks found so far are still returned).
        progress: called with the points decoded and the total.
        max_side: the longest side of the masks (``working_size``), or None for masks of the image size.

    Returns:
        ``{masks (M, h, w) bool, boxes (M, 4) int32, iou (M,) float32, stability (M,) float32, areas (M,)
        int64}``, best predicted IoU first; the masks at the working size, the boxes and areas in pixels of
        the image; the same inputs always give the same masks.
    """
    points = grid_points(points_per_side, height, width)
    total = points.shape[0]
    low: list[np.ndarray] = []
    iou: list[float] = []
    stable: list[float] = []
    for start in range(0, total, max(1, chunk)):
        if cancelled():
            break
        logits, predicted = decode_points(points[start : start + chunk])
        count, per_point = logits.shape[:2]
        flat = logits.reshape(count * per_point, *logits.shape[2:])
        scores = predicted.reshape(-1)
        stability = stability_score(flat)
        keep = (scores >= iou_threshold) & (stability >= stability_threshold) & (flat > 0).any(axis=(1, 2))
        for index in np.flatnonzero(keep):
            low.append(flat[index])
            iou.append(float(scores[index]))
            stable.append(float(stability[index]))
        progress(min(total, start + chunk), total)
    mask_size = working_size(height, width, max_side)
    empty = {
        "masks": np.zeros((0, *mask_size), dtype=bool),
        "boxes": np.zeros((0, 4), dtype=np.int32),
        "iou": np.zeros(0, dtype=np.float32),
        "stability": np.zeros(0, dtype=np.float32),
        "areas": np.zeros(0, dtype=np.int64),
    }
    if not low:
        return empty
    order = sorted(range(len(low)), key=lambda item: (-iou[item], item))[:MAX_CANDIDATES]
    candidates = np.stack([low[item] for item in order])
    kept = suppress(candidates > 0, np.asarray([iou[item] for item in order], dtype=np.float32), nms_iou)
    masks = np.stack([upscale(candidates[item], *mask_size) for item in kept])
    boxes = [scaled_box(mask_box(mask), mask_size, (height, width)) for mask in masks]
    area_scale = height * width / (mask_size[0] * mask_size[1])
    return {
        "masks": masks,
        "boxes": np.asarray(boxes, dtype=np.int32).reshape(-1, 4),
        "iou": np.asarray([iou[order[item]] for item in kept], dtype=np.float32),
        "stability": np.asarray([stable[order[item]] for item in kept], dtype=np.float32),
        "areas": np.round(masks.reshape(masks.shape[0], -1).sum(axis=1) * area_scale).astype(np.int64),
    }
