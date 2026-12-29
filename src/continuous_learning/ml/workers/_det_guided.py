"""The guided regions of the matching workers: SAM prompted where the patches look most like the exemplars.

The automatic masks of an image are found once and never change, so an object SAM did not cut there could
never be suggested. The guided regions are the masks of SAM prompted at the patches that look most like the
exemplars (``_matching.guided_points``); of the three masks of a prompt, the most alike is kept. They depend
on the exemplars of the run, so they are never cached. When the masks are not kept, they stay at the working
size of the automatic masks (``_sam_masks.working_size``) and only their boxes are scaled to the image.
"""

from typing import Any

import _matching
import _sam_masks
import numpy as np


def relative_box(box: np.ndarray, height: int, width: int) -> list[float]:
    """Turn a pixel box ``[x0, y0, x1, y1]`` into a relative ``x, y, w, h``.

    Args:
        box: the pixel box.
        height: image height.
        width: image width.

    Returns:
        Four numbers from 0 to 1.
    """
    x0, y0, x1, y1 = (float(value) for value in box)
    return [x0 / width, y0 / height, (x1 - x0) / width, (y1 - y0) / height]


def empty_regions(dim: int) -> dict[str, np.ndarray]:
    """Give no region.

    Args:
        dim: the size of an embedding.

    Returns:
        ``{boxes (0, 4), vectors (0, dim)}``.
    """
    return {"boxes": np.zeros((0, 4), dtype=np.float32), "vectors": np.zeros((0, dim), dtype=np.float32)}


def point_masks(
    sam: Any,
    found: dict[str, np.ndarray],
    size: tuple[int, int],
    pixel: np.ndarray,
    mask_size: tuple[int, int],
) -> list[np.ndarray]:
    """Decode the three masks of one point prompt, at the size of the image or at a smaller working size.

    Args:
        sam: the SAM network (``decode`` and ``decode_points``).
        found: the SAM features of the image.
        size: ``(height, width)`` of the image.
        pixel: the point ``(1, 2)`` as ``(x, y)`` in pixels.
        mask_size: ``(height, width)`` of the masks.

    Returns:
        The masks that are not empty.
    """
    if mask_size == size:
        masks, _ = sam.decode(found, size, pixel, np.ones(1, np.int32), None, True)
    else:
        logits, _ = sam.decode_points(found, size, pixel)
        masks = [_sam_masks.upscale(item, *mask_size) for item in logits[0]]
    return [mask for mask in masks if mask.any()]


def prompted_regions(
    sam: Any,
    found: dict[str, np.ndarray],
    grid: np.ndarray,
    points: np.ndarray,
    exemplars: np.ndarray,
    size: tuple[int, int],
    keep_masks: bool,
) -> dict[str, np.ndarray]:
    """Decode SAM at each guided point and keep, of its masks, the one most like the exemplars.

    Args:
        sam: the SAM network (``decode``).
        found: the SAM features of the image.
        grid: the DINOv2 patch tokens ``(H, W, D)``.
        points: the guided patches ``(G, 2)`` as ``(row, col)``.
        exemplars: the exemplar embeddings ``(E, D)``.
        size: ``(height, width)`` of the image in pixels.
        keep_masks: whether the masks are given too.

    Returns:
        ``{boxes (G, 4) relative, vectors (G, D)}`` and ``masks`` when kept.
    """
    height, width = size
    mask_size = size if keep_masks else _sam_masks.working_size(height, width, _sam_masks.WORK_SIDE)
    shape = (int(grid.shape[0]), int(grid.shape[1]))
    boxes: list[list[float]] = []
    vectors: list[np.ndarray] = []
    chosen: list[np.ndarray] = []
    for row, col in points:
        pixel = np.asarray(
            [[(col + 0.5) / shape[1] * width, (row + 0.5) / shape[0] * height]], dtype=np.float32
        )
        kept = point_masks(sam, found, size, pixel, mask_size)
        if not kept:
            continue
        pooled = np.stack([_matching.pool(grid, _matching.mask_weights(mask, shape)) for mask in kept])
        best = int(np.argmax((pooled @ exemplars.T).max(axis=1)))  # of the part and the whole, the most alike
        box = np.asarray(_sam_masks.scaled_box(_sam_masks.mask_box(kept[best]), mask_size, size), np.float32)
        boxes.append(relative_box(box, height, width))
        vectors.append(pooled[best])
        chosen.append(kept[best])
    found_regions: dict[str, np.ndarray] = {
        "boxes": np.asarray(boxes, dtype=np.float32).reshape(len(boxes), 4),
        # half precision, as the cached automatic regions, so both kinds score alike
        "vectors": np.asarray(vectors, dtype=np.float16)
        .astype(np.float32)
        .reshape(len(vectors), int(grid.shape[2])),
    }
    if keep_masks:
        found_regions["masks"] = np.asarray(chosen, dtype=bool).reshape(len(chosen), height, width)
    return found_regions


def joined(
    regions: dict[str, np.ndarray], extra: dict[str, np.ndarray], keep_masks: bool
) -> dict[str, np.ndarray]:
    """Add the guided regions of an image after its automatic ones.

    Args:
        regions: the automatic regions ``{boxes, vectors}`` (and ``masks``).
        extra: the guided regions, of the same keys.
        keep_masks: whether the masks are joined too.

    Returns:
        ``{boxes, vectors}`` of both kinds; ``regions`` itself when nothing is guided.
    """
    if not extra["boxes"].shape[0]:
        return regions
    dim = int(extra["vectors"].shape[1])
    both = {
        "boxes": np.concatenate([regions["boxes"].reshape(-1, 4), extra["boxes"]]),
        "vectors": np.concatenate([regions["vectors"].reshape(-1, dim), extra["vectors"]]),
    }
    if keep_masks:
        both["masks"] = np.concatenate([regions["masks"], extra["masks"]])
    return both
