"""Geometry checks of polygons and masks: tiny, a polygon that crosses itself, a mask in many bits.

A polygon is the stored object of kind ``polygon`` (vertices relative to the image, ``holes`` optional); a
mask is read as its pixels, or as the sizes of its connected parts (``labeling/shapes/mask_files.py`` keeps
the PNG). Each check is a pure function.
"""

from collections.abc import Sequence

import numpy as np

from continuous_learning.core.storage import JsonObject
from continuous_learning.labeling.checks.issues import ISLANDS, SELF_INTERSECTION, TINY, Issue, Limits
from continuous_learning.labeling.classes.constants import DIGITS
from continuous_learning.labeling.shapes.crossing import crossings
from continuous_learning.labeling.shapes.geometry import Mask, Polygon, polygon_to_mask, ring_area
from continuous_learning.labeling.shapes.mask_parts import part_sizes
from continuous_learning.labeling.shapes.shapes import POLYGON, polygon_of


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
        The issues (``parts_issues``).
    """
    return parts_issues(object_id, part_sizes(pixels), int(pixels.size), limits)


def parts_issues(object_id: str, sizes: Sequence[int], total: int, limits: Limits) -> list[Issue]:
    """Run the mask checks (tiny, many tiny islands) on the connected parts of one mask.

    Args:
        object_id: the id of the mask.
        sizes: the pixels of each connected part, the largest first (``mask_parts.part_sizes``).
        total: the pixels of the image.
        limits: the thresholds.

    Returns:
        The issues. ``islands`` carries ``tiny`` (parts under ``island_pixels``, the largest part never
        counts), ``parts`` and ``tiny_pixels``.
    """
    share = sum(sizes) / max(total, 1)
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
