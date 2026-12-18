"""Edges that cross: within one ring (the outline crosses itself) or between the rings of a polygon.

Two edges cross when they cut each other or when one touches the other (a vertex on an edge, or two edges on
top of each other). Edges that follow each other in a ring share a vertex and do not count.
"""

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

Edges = NDArray[np.float64]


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
    d1 = orientation(other_start, other_end, first)
    d2 = orientation(other_start, other_end, second)
    d3 = orientation(first, second, other_start)
    d4 = orientation(first, second, other_end)
    proper = (d1 * d2 < 0) & (d3 * d4 < 0)
    touching = (
        ((d1 == 0) & on_segment(other_start, other_end, first))
        | ((d2 == 0) & on_segment(other_start, other_end, second))
        | ((d3 == 0) & on_segment(first, second, other_start))
        | ((d4 == 0) & on_segment(first, second, other_end))
    )
    return int(np.count_nonzero(proper | touching))


def crossings(ring: Sequence[Sequence[float]]) -> int:
    """Count the pairs of edges of a ring that cross or touch each other (edges that share a vertex do not).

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
    total = 0
    for edge in range(count - 2):
        last = count - 1 if edge == 0 else count
        others = np.arange(edge + 2, last)
        total += hits(starts[edge], ends[edge], starts[others], ends[others])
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
