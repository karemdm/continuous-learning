"""Geometry checks of polygons and masks: tiny, a polygon that crosses itself, a mask in many bits.

A polygon is the stored object of kind ``polygon`` (vertices relative to the image, ``holes`` optional); a
mask is read as its pixels (``labeling/shapes/mask_files.py`` keeps the PNG). Each check is a pure function.
"""

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from continuous_learning.core.storage import JsonObject
from continuous_learning.labeling.checks.issues import ISLANDS, SELF_INTERSECTION, TINY, Issue, Limits
from continuous_learning.labeling.shapes.geometry import Mask, Point, Polygon, polygon_to_mask, ring_area
from continuous_learning.labeling.shapes.mask_parts import part_sizes
from continuous_learning.labeling.shapes.shapes import POLYGON, polygon_of

DIGITS = 6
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


def crossings(ring: Sequence[Point]) -> int:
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
        if not len(others):
            continue
        first = np.repeat(starts[edge : edge + 1], len(others), axis=0)
        second = np.repeat(ends[edge : edge + 1], len(others), axis=0)
        other_start, other_end = starts[others], ends[others]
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
        total += int(np.count_nonzero(proper | touching))
    return total


def polygon_share(polygon: Polygon) -> float:
    """Give the share of the image a polygon covers: its outer ring minus its holes.

    Args:
        polygon: the polygon, vertices relative to the image.

    Returns:
        The area (0 to 1); 0 for a ring with fewer than three vertices.
    """
    outer = abs(ring_area(polygon.points))
    cut = sum(abs(ring_area(hole)) for hole in polygon.holes)
    return max(outer - cut, 0.0)


def filled_share(polygon: Polygon, width: int, height: int) -> float:
    """Give the share of the image the pixels of a polygon fill (even-odd, as the editor paints it).

    The shoelace area cancels between the lobes of a ring that crosses itself, so such a polygon is measured
    by its pixels.

    Args:
        polygon: the polygon, vertices relative to the image.
        width: the width of the image in pixels.
        height: the height of the image in pixels.

    Returns:
        The filled pixels over the pixels of the image (0 for an image with no pixel).
    """
    filled = polygon_to_mask(polygon, width, height)
    return float(np.count_nonzero(filled)) / filled.size if filled.size else 0.0


def polygon_issues(objects: Sequence[JsonObject], width: int, height: int, limits: Limits) -> list[Issue]:
    """Run the polygon checks (tiny, self-intersection) on the objects of a label.

    Args:
        objects: the ``objects`` of a label (items that are not polygons are ignored).
        width: the width of the image in pixels.
        height: the height of the image in pixels.
        limits: the thresholds.

    Returns:
        The issues; ``self_intersection`` carries ``crossings`` (the pairs of edges) over all rings.
    """
    found: list[Issue] = []
    for item in objects:
        if item.get("kind") != POLYGON:
            continue
        object_id = str(item.get("id"))
        try:
            polygon = polygon_of(item)
        except (KeyError, TypeError, ValueError):
            continue
        crossed = sum(crossings(ring) for ring in (polygon.points, *polygon.holes))
        share = filled_share(polygon, width, height) if crossed else polygon_share(polygon)
        if share < limits.min_area:
            values = {
                "area": round(share, DIGITS),
                "min_area": limits.min_area,
                "pixels": round(share * width * height, 2),
            }
            found.append(Issue(object_id, TINY, values))
        if crossed:
            found.append(Issue(object_id, SELF_INTERSECTION, {"crossings": crossed}))
    return found


def mask_issues(object_id: str, pixels: Mask, limits: Limits) -> list[Issue]:
    """Run the mask checks (tiny, many tiny islands) on the pixels of one mask.

    Args:
        object_id: the id of the mask.
        pixels: ``(height, width)`` booleans.
        limits: the thresholds.

    Returns:
        The issues. ``islands`` carries ``tiny`` (parts under ``island_pixels``, the largest part never
        counts), ``parts`` and ``tiny_pixels``.
    """
    total = max(int(pixels.size), 1)
    sizes = part_sizes(pixels)
    share = sum(sizes) / total
    found: list[Issue] = []
    if share < limits.min_area:
        values = {"area": round(share, DIGITS), "min_area": limits.min_area, "pixels": sum(sizes)}
        found.append(Issue(object_id, TINY, values))
    tiny = [size for size in sizes[1:] if size < limits.island_pixels]
    if len(tiny) >= limits.island_count:
        values = {
            "tiny": len(tiny),
            "parts": len(sizes),
            "tiny_pixels": sum(tiny),
            "min_pixels": limits.island_pixels,
        }
        found.append(Issue(object_id, ISLANDS, values))
    return found
