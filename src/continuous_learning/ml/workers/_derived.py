"""Boxes from the map of a region model: threshold, morphology and connected components (NumPy only).

``det-derived-regions`` turns the probability plane of a class into a mask, cleans it, labels its connected
components and gives the box around each one, with the mean probability of its cells as the score. Nothing
here knows about files or networks.
"""

import numpy as np
from numpy.typing import NDArray

MORPHOLOGIES = ("none", "open", "close", "open_close")
NEIGHBOURS = ((1, 0), (-1, 0), (0, 1), (0, -1))  # 4-connectivity


def shifted(mask: NDArray[np.bool_], rows: int, columns: int, fill: bool) -> NDArray[np.bool_]:
    """Move a mask by whole cells, filling what comes in.

    Args:
        mask: ``(h, w)`` booleans.
        rows: cells down (negative: up).
        columns: cells right (negative: left).
        fill: the value of the cells that come in from outside.

    Returns:
        The moved mask.
    """
    height, width = mask.shape
    moved = np.full(mask.shape, fill, dtype=np.bool_)
    source_rows = slice(max(0, -rows), min(height, height - rows))
    target_rows = slice(max(0, rows), min(height, height + rows))
    source_columns = slice(max(0, -columns), min(width, width - columns))
    target_columns = slice(max(0, columns), min(width, width + columns))
    moved[target_rows, target_columns] = mask[source_rows, source_columns]
    return moved


def erode(mask: NDArray[np.bool_]) -> NDArray[np.bool_]:
    """Take one cell off the border of every blob (4-connectivity; the image edge does not erode).

    Args:
        mask: ``(h, w)`` booleans.

    Returns:
        The eroded mask.
    """
    result = mask.copy()
    for rows, columns in NEIGHBOURS:
        result &= shifted(mask, rows, columns, True)
    return result


def dilate(mask: NDArray[np.bool_]) -> NDArray[np.bool_]:
    """Add one cell around every blob (4-connectivity).

    Args:
        mask: ``(h, w)`` booleans.

    Returns:
        The dilated mask.
    """
    result = mask.copy()
    for rows, columns in NEIGHBOURS:
        result |= shifted(mask, rows, columns, False)
    return result


def clean(mask: NDArray[np.bool_], morphology: str) -> NDArray[np.bool_]:
    """Clean a mask of speckles and small holes.

    Args:
        mask: ``(h, w)`` booleans.
        morphology: ``none``, ``open`` (erode then dilate: drops specks), ``close`` (dilate then erode: fills
            small gaps) or ``open_close``.

    Returns:
        The cleaned mask.
    """
    result = mask
    if morphology in ("open", "open_close"):
        result = dilate(erode(result))
    if morphology in ("close", "open_close"):
        result = erode(dilate(result))
    return result


def label_components(mask: NDArray[np.bool_]) -> tuple[NDArray[np.int32], int]:
    """Label the 4-connected components of a mask.

    Args:
        mask: ``(h, w)`` booleans.

    Returns:
        ``(labels, count)``: an ``int32`` image with 0 for the background and 1 to ``count`` for the blobs, in
        the order of their first cell (rows, then columns).
    """
    labels = np.zeros(mask.shape, dtype=np.int32)
    height, width = mask.shape
    count = 0
    for row, column in zip(*np.nonzero(mask), strict=True):
        if labels[row, column]:
            continue
        count += 1
        labels[row, column] = count
        stack = [(int(row), int(column))]
        while stack:
            y, x = stack.pop()
            for step_y, step_x in NEIGHBOURS:
                next_y, next_x = y + step_y, x + step_x
                if (
                    0 <= next_y < height
                    and 0 <= next_x < width
                    and mask[next_y, next_x]
                    and not labels[next_y, next_x]
                ):
                    labels[next_y, next_x] = count
                    stack.append((next_y, next_x))
    return labels, count


def anomaly_plane(values: NDArray[np.float32], median: float, threshold: float) -> NDArray[np.float32]:
    """Put an anomaly map on the scale of its version: 0 at the median Normal score, 0.5 at the threshold.

    Args:
        values: the patch scores of one image.
        median: the median of the Normal scores of the version.
        threshold: its threshold.

    Returns:
        float32 values from 0 to 1 (``(value - median) / (2 * (threshold - median))``, clipped); 0 or 1 on
        either side of the median when the threshold is not above it.
    """
    span = 2.0 * (threshold - median)
    if span <= 0.0:
        return (values > median).astype(np.float32)
    result: NDArray[np.float32] = np.clip((values - median) / span, 0.0, 1.0).astype(np.float32)
    return result


def plane_boxes(
    plane: NDArray[np.floating],
    threshold: float,
    min_area: float,
    morphology: str,
    relative: float = 0.0,
) -> list[tuple[list[float], float]]:
    """Give the boxes of the blobs of one probability plane.

    Args:
        plane: ``(h, w)`` probabilities of one class, at the resolution of the model.
        threshold: the least probability of a cell of a blob.
        min_area: the share of the image (0 to 1) a blob needs at least; smaller ones are left out.
        morphology: how the mask is cleaned (``MORPHOLOGIES``).
        relative: the share of the largest blob of the plane (0 to 1) a blob needs at least; smaller ones are
            left out (0 keeps every blob that passes ``min_area``).

    Returns:
        ``[(bbox, score)]``: ``bbox`` is the relative ``[x, y, w, h]`` of a blob and ``score`` the mean
        probability of its cells, in the order of the blobs.
    """
    height, width = plane.shape
    labels, count = label_components(clean(plane >= threshold, morphology))
    found: list[tuple[list[float], float]] = []
    sizes = [int((labels == number).sum()) for number in range(1, count + 1)]
    largest = max(sizes, default=0)
    for number in range(1, count + 1):
        inside = labels == number
        cells = sizes[number - 1]
        if cells / (height * width) < min_area or cells < relative * largest:
            continue
        rows = np.flatnonzero(inside.any(axis=1))
        columns = np.flatnonzero(inside.any(axis=0))
        bbox = [
            round(float(columns[0]) / width, 6),
            round(float(rows[0]) / height, 6),
            round(float(columns[-1] + 1 - columns[0]) / width, 6),
            round(float(rows[-1] + 1 - rows[0]) / height, 6),
        ]
        score = float(np.clip(plane[inside].astype(np.float64).mean(), 0.0, 1.0))
        found.append((bbox, round(score, 6)))
    return found
