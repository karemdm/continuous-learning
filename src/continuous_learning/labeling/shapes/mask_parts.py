"""The connected parts of a mask: a region answered as one unit becomes one mask object per part.

Two pixels are in the same part when they share an edge (4-connectivity, as ``shapes.trace`` keeps two
pixels that touch only by a corner in separate rings). The parts are found on the runs of set pixels of each
row, so the work follows the number of runs, not the number of pixels of the image.
"""

from collections.abc import Iterator

import numpy as np

from continuous_learning.labeling.shapes.geometry import Mask

SPECK_SHARE = 0.001  # a part smaller than this share of the image is a speck, not an object


def find(parents: list[int], item: int) -> int:
    """Give the root of the set an item belongs to (path halving).

    Args:
        parents: the union-find forest.
        item: the index of a run.

    Returns:
        The index of the root.
    """
    while parents[item] != item:
        parents[item] = parents[parents[item]]
        item = parents[item]
    return item


def row_runs(mask: Mask) -> list[tuple[int, int, int]]:
    """List the runs of set pixels of every row.

    Args:
        mask: ``(height, width)`` booleans.

    Returns:
        ``(row, first column, one past the last column)`` of each run, top to bottom, left to right.
    """
    padded = np.pad(np.asarray(mask, dtype=np.int8), ((0, 0), (1, 1)))
    edges = np.diff(padded, axis=1)
    rows, starts = np.nonzero(edges == 1)
    _, ends = np.nonzero(edges == -1)  # row-major order: the n-th end closes the n-th start
    return list(zip(rows.tolist(), starts.tolist(), ends.tolist(), strict=True))


def grouped_runs(mask: Mask) -> tuple[list[tuple[int, int, int]], dict[int, list[int]], dict[int, int]]:
    """Group the runs of a mask into connected parts.

    Args:
        mask: ``(height, width)`` booleans.

    Returns:
        The runs (``row_runs``), the numbers of the runs of each part by the root of the part, and the
        pixels of each part by the same root.
    """
    runs = row_runs(mask)
    parents = list(range(len(runs)))
    rows: dict[int, list[int]] = {}
    for number, (row, _, _) in enumerate(runs):
        rows.setdefault(row, []).append(number)
    for row, numbers in rows.items():
        below = rows.get(row + 1, [])
        cursor = 0
        for upper in numbers:
            _, first, last = runs[upper]
            while cursor < len(below) and runs[below[cursor]][2] <= first:
                cursor += 1
            probe = cursor
            while probe < len(below) and runs[below[probe]][1] < last:
                parents[find(parents, below[probe])] = find(parents, upper)
                probe += 1
    parts: dict[int, list[int]] = {}
    for number in range(len(runs)):
        parts.setdefault(find(parents, number), []).append(number)
    sizes = {root: sum(runs[item][2] - runs[item][1] for item in numbers) for root, numbers in parts.items()}
    return runs, parts, sizes


def part_sizes(mask: Mask) -> list[int]:
    """Give the pixels of each connected part of a mask without building the parts.

    Args:
        mask: ``(height, width)`` booleans.

    Returns:
        The pixels of each part, the largest first; empty for a mask with no pixel set.
    """
    return sorted(grouped_runs(mask)[2].values(), reverse=True)


def connected_parts(mask: Mask) -> Iterator[Mask]:
    """Split a mask into its connected parts, one at a time (the parts are never all in memory together).

    Args:
        mask: ``(height, width)`` booleans.

    Yields:
        The pixels of each part as a mask of the same size, the largest part first (a tie goes to the one
        nearer the top left). Nothing for a mask with no pixel set.
    """
    runs, parts, sizes = grouped_runs(mask)
    for root in sorted(parts, key=lambda key: (-sizes[key], parts[key][0])):
        painted = np.zeros(mask.shape, dtype=bool)
        for item in parts[root]:
            row, first, last = runs[item]
            painted[row, first:last] = True
        yield painted


def kept_parts(mask: Mask) -> list[Mask]:
    """Split a mask into the parts that are objects: every connected part but the specks.

    A speck is a part smaller than ``SPECK_SHARE`` of the image. The largest part is kept even when it is a
    speck, so a mask with a pixel set always gives a part.

    Args:
        mask: ``(height, width)`` booleans.

    Returns:
        The parts, the largest first; empty for a mask with no pixel set.
    """
    limit = SPECK_SHARE * mask.size
    parts: list[Mask] = []
    for part in connected_parts(mask):
        if parts and int(part.sum()) < limit:
            break  # the parts come largest first: the rest are specks too
        parts.append(part)
    return parts
