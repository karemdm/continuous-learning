"""Leave out the regions of the matching families that are a part of another one, or the background around it.

SAM cuts an object and its parts (the head, the legs, the wheel of a car) as separate regions, and the
matching scores each one against the exemplars, so the parts often score as high as the whole object. The box
IoU of the suppression cannot tell them apart: a small part inside a large object has a low IoU with it. Among
the regions at or above the score threshold, of one class:

- **Background.** With masks, a region whose box holds a smaller region of its class while its mask leaves
  that region out (less than ``HOLE_SHARE`` of it) is the background around an object, not an object.
- **Parts.** A region that lies for ``NESTED_SHARE`` of its own area or more inside a larger one is a part of
  it; the whole object stays, whatever the scores. The share is measured on the masks when the family keeps
  them, on the boxes otherwise. A region whose box covers ``FRAME_SHARE`` of the image or more holds every
  other one and is never the whole of the regions inside it.

Regions under the threshold are left as they are: the core and the levels of the suggestions deal with them.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

NESTED_SHARE = 0.8  # a region this much inside a larger one of its class is a part of it
HOLE_SHARE = 0.2  # a mask that covers less than this of a region inside its box goes around it
FRAME_SHARE = 0.95  # a box this large (of the image area) is never the whole of the regions inside it


def box_share(inner: Sequence[float], outer: Sequence[float]) -> float:
    """Give the share of the area of a box that lies inside another one.

    Args:
        inner: relative ``[x, y, w, h]`` of the box measured.
        outer: relative ``[x, y, w, h]`` of the other box.

    Returns:
        The intersection over the area of ``inner``, from 0 to 1 (0 when ``inner`` has no area).
    """
    width = min(inner[0] + inner[2], outer[0] + outer[2]) - max(inner[0], outer[0])
    height = min(inner[1] + inner[3], outer[1] + outer[3]) - max(inner[1], outer[1])
    area = float(inner[2] * inner[3])
    return max(0.0, float(width)) * max(0.0, float(height)) / area if area > 0 else 0.0


def mask_share(inner: np.ndarray, outer: np.ndarray) -> float:
    """Give the share of the pixels of a mask that the other mask covers.

    Args:
        inner: the mask measured ``(H, W)``.
        outer: the other mask ``(H, W)``.

    Returns:
        From 0 to 1 (0 for an empty ``inner``).
    """
    count = int(inner.sum())
    return float(np.logical_and(inner, outer).sum()) / count if count else 0.0


@dataclass(frozen=True)
class Overlaps:
    """How much each region of an image lies inside each other one of its class, measured once per image.

    Attributes:
        boxes: ``(R, R)`` the share of the box of row ``i`` inside the box of column ``j`` (0 across classes).
        inside: ``(R, R)`` the same share on the masks when there are masks, else the box share.
        areas: ``(R,)`` the area of each region (pixels of its mask, or the relative area of its box).
        frame: ``(R,)`` True for a box that covers ``FRAME_SHARE`` of the image or more.
        masked: whether ``inside`` was measured on masks.
    """

    boxes: np.ndarray
    inside: np.ndarray
    areas: np.ndarray
    frame: np.ndarray
    masked: bool


def overlaps(
    boxes: np.ndarray, labels: np.ndarray, rows: Sequence[int], masks: np.ndarray | None = None
) -> Overlaps:
    """Measure how much the given regions lie inside each other, class by class.

    Args:
        boxes: ``(R, 4)`` relative ``x, y, w, h``.
        labels: the class index of each region (-1 for none).
        rows: the regions to measure (the others stay at 0).
        masks: ``(R, H, W)`` when the family keeps the masks, else None.

    Returns:
        The shares; a mask share is only measured where the boxes overlap by ``HOLE_SHARE`` or more.
    """
    count = len(labels)
    pixels = masks if masks is not None and masks.shape[0] == count and count > 0 else None
    box = np.zeros((count, count), dtype=np.float32)
    inside = np.zeros((count, count), dtype=np.float32)
    for inner in rows:
        for outer in rows:
            if inner != outer and labels[inner] == labels[outer] and labels[inner] >= 0:
                box[inner, outer] = box_share(boxes[inner], boxes[outer])
                if pixels is not None and box[inner, outer] >= HOLE_SHARE:
                    inside[inner, outer] = mask_share(pixels[inner], pixels[outer])
    masked = pixels is not None
    if pixels is not None:
        areas = pixels.reshape(count, -1).sum(axis=1).astype(np.float64)
    else:
        inside = box.copy()
        areas = (boxes[:, 2] * boxes[:, 3]).astype(np.float64) if count else np.zeros(0)
    frame = (boxes[:, 2] * boxes[:, 3] >= FRAME_SHARE) if count else np.zeros(0, dtype=bool)
    return Overlaps(box, inside, areas, frame, masked)


def larger(found: Overlaps, outer: int, inner: int) -> bool:
    """Tell whether a region is the larger of two (of two equal ones, the first).

    Args:
        found: the overlaps of the image.
        outer: the region that may hold the other.
        inner: the region that may be held.

    Returns:
        True when ``outer`` is larger.
    """
    return (found.areas[outer], -outer) > (found.areas[inner], -inner)


def nested(found: Overlaps, labels: np.ndarray, scores: np.ndarray, threshold: float) -> set[int]:
    """Find the regions at or above the threshold that are the background around, or a part of, another one.

    Args:
        found: the overlaps of the image (``overlaps``), measured on every region considered.
        labels: the class index of each region (-1 for none).
        scores: the score of each region.
        threshold: the score from which a region is suggested.

    Returns:
        The regions to leave out.
    """
    chosen = [row for row in range(len(scores)) if scores[row] >= threshold and labels[row] >= 0]
    dropped: set[int] = set()
    if found.masked:
        dropped = {
            outer
            for outer in chosen
            for inner in chosen
            if larger(found, outer, inner)
            and found.boxes[inner, outer] >= NESTED_SHARE
            and found.inside[inner, outer] < HOLE_SHARE
        }
    chosen = [row for row in chosen if row not in dropped]
    for inner in chosen:
        if any(
            not found.frame[outer]
            and larger(found, outer, inner)
            and found.inside[inner, outer] >= NESTED_SHARE
            for outer in chosen
        ):
            dropped.add(inner)
    return dropped


def left_out(
    boxes: np.ndarray,
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    masks: np.ndarray | None = None,
) -> set[int]:
    """Find the regions of one image to leave out at a threshold (``nested`` on fresh ``overlaps``).

    Args:
        boxes: ``(R, 4)`` relative ``x, y, w, h``.
        labels: the class index of each region (-1 for none).
        scores: the score of each region.
        threshold: the score from which a region is suggested.
        masks: ``(R, H, W)`` when the family keeps the masks, else None.

    Returns:
        The regions to leave out.
    """
    rows = [row for row in range(len(scores)) if scores[row] >= threshold and labels[row] >= 0]
    return nested(overlaps(boxes, labels, rows, masks), labels, scores, threshold)
