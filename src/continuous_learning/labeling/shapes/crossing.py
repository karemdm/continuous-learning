"""Edges that cross: within one ring (the outline crosses itself) or between the rings of a polygon.

Two edges cross when they cut each other or when one touches the other (a vertex on an edge, or two edges on
top of each other). Edges that follow each other in a ring share a vertex and do not count.
"""

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

Edges = NDArray[np.float64]

PAIRS_PER_BLOCK = 1 << 20  # pairs of edges checked in one go by ``crossings``


def orientation(first: Edges, second: Edges, third: Edges) -> Edges:
    """Give the side a point is on of the line through two points (the cross product).

    Args:
        first: ``(n, 2)`` start of each line.
        second: ``(n, 2)`` end of each line.
        third: ``(n, 2)`` the point.

    Returns:
        Positive on one side, negative on the other, 0 on the line.
    """
    return (second[:, 0] - first[:, 0]) * (third[:, 1] - first[:, 1]) - (second[:, 1] - first[:, 1]) * (
        third[:, 0] - first[:, 0]
    )


def on_segment(first: Edges, second: Edges, third: Edges) -> NDArray[np.bool_]:
    """Tell whether points that lie on the line of a segment are within its ends.

    Args:
        first: ``(n, 2)`` start of each segment.
        second: ``(n, 2)`` end of each segment.
        third: ``(n, 2)`` the points.

    Returns:
        Booleans: True when the point is inside the bounding box of the segment.
    """
    inside_x = (np.minimum(first[:, 0], second[:, 0]) <= third[:, 0]) & (
        third[:, 0] <= np.maximum(first[:, 0], second[:, 0])
    )
    inside_y = (np.minimum(first[:, 1], second[:, 1]) <= third[:, 1]) & (
        third[:, 1] <= np.maximum(first[:, 1], second[:, 1])
    )
    return inside_x & inside_y


def pair_hits(start: Edges, end: Edges, other_start: Edges, other_end: Edges) -> int:
    """Count the pairs of edges, taken row by row, that cross or touch.

    Args:
        start: ``(n, 2)`` start of the first edge of each pair.
        end: ``(n, 2)`` end of the first edge of each pair.
        other_start: ``(n, 2)`` start of the second edge of each pair.
        other_end: ``(n, 2)`` end of the second edge of each pair.

    Returns:
        How many pairs cut or touch each other.
    """
    d1 = orientation(other_start, other_end, start)
    d2 = orientation(other_start, other_end, end)
    d3 = orientation(start, end, other_start)
    d4 = orientation(start, end, other_end)
    proper = (d1 * d2 < 0) & (d3 * d4 < 0)
    touching = (
        ((d1 == 0) & on_segment(other_start, other_end, start))
        | ((d2 == 0) & on_segment(other_start, other_end, end))
        | ((d3 == 0) & on_segment(start, end, other_start))
        | ((d4 == 0) & on_segment(start, end, other_end))
    )
    return int(np.count_nonzero(proper | touching))


def hits(start: Edges, end: Edges, other_start: Edges, other_end: Edges) -> int:
    """Count the edges of a list that cross or touch one edge.

    Args:
        start: ``(2,)`` start of the edge.
        end: ``(2,)`` end of the edge.
        other_start: ``(n, 2)`` start of the other edges.
        other_end: ``(n, 2)`` end of the other edges.

    Returns:
        How many of the other edges cut or touch the edge.
    """
    if not len(other_start):
        return 0
    first = np.repeat(start.reshape(1, 2), len(other_start), axis=0)
    second = np.repeat(end.reshape(1, 2), len(other_start), axis=0)
    return pair_hits(first, second, other_start, other_end)


def crossings(ring: Sequence[Sequence[float]]) -> int:
    """Count the pairs of edges of a ring that cross or touch each other (edges that share a vertex do not).

    The pairs are checked together, ``PAIRS_PER_BLOCK`` at most at a time, so a ring of many vertices does
    not take a call per edge nor a table of every pair at once.

    Args:
        ring: the vertices in order (the last one joins the first), in any unit.

    Returns:
        The number of pairs; 0 for a simple ring and for fewer than four vertices.
    """
    points = np.asarray(ring, dtype=np.float64).reshape(-1, 2)
    count = len(points)
    if count < 4:
        return 0
    starts, ends = points, np.roll(points, -1, axis=0)
    # edge ``i`` is checked against the edges ``i + 2`` to ``count - 1`` (the first edge leaves out the last,
    # which shares its start): ``count - 2 - i`` pairs, one fewer for the first edge
    edges = np.arange(count - 2)
    sizes = count - 2 - edges
    sizes[0] -= 1
    total = 0
    begin = 0
    while begin < len(edges):
        fit = int(np.searchsorted(np.cumsum(sizes[begin:]), PAIRS_PER_BLOCK, side="right"))
        stop = begin + max(fit, 1)
        counts = sizes[begin:stop]
        first = np.repeat(edges[begin:stop], counts)
        second = first + 2 + np.arange(len(first)) - np.repeat(np.cumsum(counts) - counts, counts)
        total += pair_hits(starts[first], ends[first], starts[second], ends[second])
        begin = stop
    return total


def rings_cross(rings: Sequence[Sequence[Sequence[float]]]) -> bool:
    """Tell whether the rings of a polygon cross: a ring itself, or two of its rings (a hole and the outline).

    Args:
        rings: the outer ring and its holes, vertices in order, in any unit.

    Returns:
        True when an edge cuts or touches another edge it does not follow in its ring.
    """
    arrays = [np.asarray(ring, dtype=np.float64).reshape(-1, 2) for ring in rings if len(ring)]
    if any(crossings(ring) for ring in rings):
        return True
    for index, ring in enumerate(arrays):
        rest = arrays[index + 1 :]
        if not rest:
            break
        other_start = np.concatenate(rest)
        other_end = np.concatenate([np.roll(item, -1, axis=0) for item in rest])
        ends = np.roll(ring, -1, axis=0)
        for edge in range(len(ring)):
            if hits(ring[edge], ends[edge], other_start, other_end):
                return True
    return False
