"""Polygon geometry: checking rings, filling them into a mask, and tracing a mask back into polygons.

Pixels are filled by their centre: pixel ``(row, col)`` covers ``[col, col + 1) x [row, row + 1)`` in pixel
units and belongs to a polygon when its centre ``(col + 0.5, row + 0.5)`` is inside, with the even-odd rule
(so a hole is a ring inside the outer ring). ``mask_to_polygons`` follows the edges of the pixels, so the
polygons of a mask fill exactly that mask again before ``simplify`` removes the vertices closer than the
tolerance to the outline (Douglas-Peucker). Pixels that touch only by a corner are separate parts.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from continuous_learning.core.errors_labels import ShapeDegenerate, ShapeInvalid

DIGITS = 6  # relative coordinates are rounded to 1e-6, as boxes are


POINTS_MAX = 10_000  # vertices of one ring


MASK_TO_POLYGON_TOLERANCE = 0.5  # pixels: the default of ``mask_to_polygons``


Point = tuple[float, float]


Ring = tuple[Point, ...]


Mask = NDArray[np.bool_]


@dataclass(frozen=True)
class Polygon:
    """A polygon: the outer ring and the holes cut out of it, in the units of the caller.

    Attributes:
        points: the vertices of the outer ring, in order (the last one joins the first).
        holes: the rings cut out of it.
    """

    points: Ring
    holes: tuple[Ring, ...] = ()


def clean_ring(points: object, index: int, width: int, height: int) -> Ring:
    """Check the vertices of a ring sent by a client and clamp them to the image.

    Args:
        points: the vertices as sent, ``[[x, y], ...]`` relative to the image.
        index: the position of the object in the request (for the error).
        width: the width of the image in pixels.
        height: the height of the image in pixels.

    Returns:
        The vertices clamped to 0 to 1 and rounded to 1e-6, without a vertex equal to the one before it.

    Raises:
        ShapeInvalid: if it is not a list of pairs of finite numbers, or has over ``POINTS_MAX`` vertices.
        ShapeDegenerate: if fewer than three vertices are left, or the ring has less than one pixel of area
            and fills no pixel (``has_area``).
    """
    if not isinstance(points, Sequence) or isinstance(points, str) or len(points) > POINTS_MAX:
        raise ShapeInvalid(index)
    ring: list[Point] = []
    for item in points:
        if not isinstance(item, Sequence) or isinstance(item, str) or len(item) != 2:
            raise ShapeInvalid(index)
        if not all(isinstance(value, int | float) and math.isfinite(value) for value in item):
            raise ShapeInvalid(index)
        point = (
            round(min(max(float(item[0]), 0.0), 1.0), DIGITS),
            round(min(max(float(item[1]), 0.0), 1.0), DIGITS),
        )
        if not ring or ring[-1] != point:
            ring.append(point)
    if len(ring) > 1 and ring[0] == ring[-1]:
        ring.pop()
    if len(ring) < 3 or not has_area([(x * width, y * height) for x, y in ring]):
        raise ShapeDegenerate(index)
    return tuple(ring)


def has_area(ring: Sequence[Point]) -> bool:
    """Tell whether a ring covers something: one pixel of area, or a pixel it fills.

    The signed area is not enough alone: the lobes of a ring that crosses itself (a "bow tie") turn opposite
    ways and cancel, though the even-odd rule of ``rasterize`` fills them. So a ring of less than one pixel
    of signed area is filled, in its bounding box only, and kept when it fills a pixel.

    Args:
        ring: the vertices in pixel units.

    Returns:
        True when the absolute signed area is at least one pixel or the ring fills at least one pixel.
    """
    if abs(ring_area(ring)) >= 1.0:
        return True
    xs = [point[0] for point in ring]
    ys = [point[1] for point in ring]
    left, top = math.floor(min(xs)), math.floor(min(ys))
    width, height = math.ceil(max(xs)) - left, math.ceil(max(ys)) - top
    shifted = [(x - left, y - top) for x, y in ring]
    return bool(rasterize([shifted], width, height).any())


def ring_area(ring: Sequence[Point]) -> float:
    """Give the signed area of a ring (shoelace).

    Args:
        ring: the vertices.

    Returns:
        The area; positive when the ring turns clockwise on the screen (y down), as an outer ring of
        ``mask_to_polygons`` does, negative for its holes.
    """
    if len(ring) < 3:
        return 0.0
    xs = np.array([point[0] for point in ring], dtype=np.float64)
    ys = np.array([point[1] for point in ring], dtype=np.float64)
    return float(np.sum(xs * np.roll(ys, -1) - np.roll(xs, -1) * ys) / 2.0)


def rasterize(rings: Sequence[Sequence[Point]], width: int, height: int) -> Mask:
    """Fill rings with the even-odd rule, pixel by pixel centre.

    Args:
        rings: the rings in pixel units (an outer ring and its holes, or several polygons).
        width: the width of the image in pixels.
        height: the height of the image in pixels.

    Returns:
        ``(height, width)`` booleans, True for each pixel whose centre is inside an odd number of rings.
    """
    starts = [np.asarray(ring, dtype=np.float64).reshape(-1, 2) for ring in rings if len(ring) >= 3]
    if not starts or width <= 0 or height <= 0:
        return np.zeros((max(height, 0), max(width, 0)), dtype=bool)
    first_points = np.concatenate(starts)
    second_points = np.concatenate([np.roll(ring, -1, axis=0) for ring in starts])
    sloped = first_points[:, 1] != second_points[:, 1]
    a = first_points[sloped]
    b = second_points[sloped]
    low = np.minimum(a[:, 1], b[:, 1])
    high = np.maximum(a[:, 1], b[:, 1])
    # the rows whose centre ``row + 0.5`` is in ``[low, high)``
    first = np.clip(np.ceil(low - 0.5), 0, height).astype(np.int64)
    last = np.clip(np.ceil(high - 0.5), 0, height).astype(np.int64)
    counts = np.maximum(last - first, 0)
    edge = np.repeat(np.arange(len(a)), counts)
    offsets = np.arange(int(counts.sum())) - np.repeat(np.cumsum(counts) - counts, counts)
    rows = np.repeat(first, counts) + offsets
    share = (rows + 0.5 - a[edge, 1]) / (b[edge, 1] - a[edge, 1])
    xs = a[edge, 0] + share * (b[edge, 0] - a[edge, 0])
    # a crossing at x flips every pixel whose centre is right of it: the first is ``ceil(x - 0.5)``
    cols = np.clip(np.ceil(xs - 0.5), 0, width).astype(np.int64)
    flips = np.zeros((height, width + 1), dtype=np.uint8)
    np.bitwise_xor.at(flips, (rows, cols), np.uint8(1))
    filled: Mask = np.bitwise_xor.accumulate(flips, axis=1)[:, :width].astype(bool)
    return filled


def polygon_to_mask(polygon: Polygon, width: int, height: int) -> Mask:
    """Fill a polygon relative to the image into a mask of the image.

    Args:
        polygon: the polygon, vertices relative to the image.
        width: the width of the image in pixels.
        height: the height of the image in pixels.

    Returns:
        ``(height, width)`` booleans.
    """
    rings = [polygon.points, *polygon.holes]
    return rasterize([[(x * width, y * height) for x, y in ring] for ring in rings], width, height)


def trace(mask: Mask) -> list[Ring]:
    """Follow the outlines of a mask along the edges of its pixels.

    Each edge between a set pixel and an unset one (or the border) is walked with the set pixel on its
    right, so an outer ring turns clockwise on the screen and a hole the other way. Where two set pixels
    touch only by a corner, the walk turns right, so they stay in separate rings.

    Args:
        mask: ``(height, width)`` booleans.

    Returns:
        The rings in pixel units, only their corners (no vertex in the middle of a straight run).
    """
    grid = np.pad(np.asarray(mask, dtype=bool), 1)
    width = grid.shape[1] - 2
    inner = grid[1:-1, 1:-1]
    stride = width + 1
    starts: list[NDArray[np.int64]] = []
    ends: list[NDArray[np.int64]] = []
    kinds: list[NDArray[np.int64]] = []
    # (pixel has no neighbour on that side, start corner, end corner, direction)
    sides = (
        (inner & ~grid[:-2, 1:-1], (0, 0), (1, 0), 0),  # top edge, walked east
        (inner & ~grid[1:-1, 2:], (1, 0), (1, 1), 1),  # right edge, walked south
        (inner & ~grid[2:, 1:-1], (1, 1), (0, 1), 2),  # bottom edge, walked west
        (inner & ~grid[1:-1, :-2], (0, 1), (0, 0), 3),  # left edge, walked north
    )
    for found, start, end, direction in sides:
        rows, cols = np.nonzero(found)
        starts.append((rows + start[1]) * stride + cols + start[0])
        ends.append((rows + end[1]) * stride + cols + end[0])
        kinds.append(np.full(len(rows), direction, dtype=np.int64))
    start_keys = np.concatenate(starts)
    end_keys = np.concatenate(ends)
    directions = np.concatenate(kinds)
    if not len(start_keys):
        return []
    leaving: dict[int, list[int]] = {}
    for edge, key in enumerate(start_keys.tolist()):
        leaving.setdefault(key, []).append(edge)
    used = np.zeros(len(start_keys), dtype=bool)
    rings: list[Ring] = []
    for first in range(len(start_keys)):
        if used[first]:
            continue
        corners: list[Point] = []
        edge = first
        while True:
            used[edge] = True
            direction = int(directions[edge])
            choices = leaving[int(end_keys[edge])]
            following = choices[0]
            if len(choices) > 1:
                right = (direction + 1) % 4
                following = next((item for item in choices if directions[item] == right), choices[0])
            if int(directions[following]) != direction:
                key = int(end_keys[edge])
                corners.append((float(key % stride), float(key // stride)))
            edge = following
            if edge == first:
                break
        rings.append(tuple(corners))
    return rings


def simplify(ring: Ring, tolerance: float) -> Ring:
    """Remove the vertices of a closed ring that are closer than a tolerance to the outline (Douglas-Peucker).

    Args:
        ring: the vertices.
        tolerance: the largest distance a removed vertex may have from the simplified outline, in the units of
            the ring; 0 or less keeps the ring as it is.

    Returns:
        The simplified ring; the ring as it was when fewer than three vertices would be left.
    """
    if tolerance <= 0 or len(ring) <= 4:
        return ring
    points = np.asarray(ring, dtype=np.float64)
    distances = np.hypot(points[:, 0] - points[0, 0], points[:, 1] - points[0, 1])
    far = int(np.argmax(distances))
    closed = np.vstack((points, points[:1]))
    keep = np.zeros(len(closed), dtype=bool)
    keep[[0, far, len(closed) - 1]] = True
    stack = [(0, far), (far, len(closed) - 1)]
    while stack:
        low, high = stack.pop()
        if high - low < 2:
            continue
        segment = closed[high] - closed[low]
        between = closed[low + 1 : high] - closed[low]
        length = float(np.hypot(segment[0], segment[1]))
        if length == 0.0:
            gaps = np.hypot(between[:, 0], between[:, 1])
        else:
            gaps = np.abs(segment[0] * between[:, 1] - segment[1] * between[:, 0]) / length
        worst = int(np.argmax(gaps))
        if gaps[worst] > tolerance:
            middle = low + 1 + worst
            keep[middle] = True
            stack.extend(((low, middle), (middle, high)))
    kept = closed[:-1][keep[:-1]]
    if len(kept) < 3:
        return ring
    return tuple((float(x), float(y)) for x, y in kept)


def inside(point: Point, ring: Ring) -> bool:
    """Tell whether a point is inside a ring (even-odd rule).

    Args:
        point: the point.
        ring: the vertices of the ring.

    Returns:
        True when a ray from the point crosses the ring an odd number of times.
    """
    xs = np.array([item[0] for item in ring], dtype=np.float64)
    ys = np.array([item[1] for item in ring], dtype=np.float64)
    next_xs = np.roll(xs, -1)
    next_ys = np.roll(ys, -1)
    spans = (ys > point[1]) != (next_ys > point[1])
    with np.errstate(divide="ignore", invalid="ignore"):
        cross = xs + (point[1] - ys) * (next_xs - xs) / (next_ys - ys)
    return bool(np.count_nonzero(spans & (point[0] < cross)) % 2)


def hole_point(ring: Ring) -> Point:
    """Give the centre of a pixel of the hole a traced hole ring goes round.

    Args:
        ring: a ring of ``trace`` that turns counter-clockwise on the screen (a hole).

    Returns:
        The centre of the unset pixel on the left of its first edge.
    """
    (x0, y0), (x1, y1) = ring[0], ring[1]
    step_x = (x1 > x0) - (x1 < x0)
    step_y = (y1 > y0) - (y1 < y0)
    return (x0 + 0.5 * step_x + 0.5 * step_y, y0 + 0.5 * step_y - 0.5 * step_x)


def mask_to_polygons(
    mask: Mask, tolerance: float = MASK_TO_POLYGON_TOLERANCE, *, relative: bool = True
) -> list[Polygon]:
    """Turn a mask into polygons with holes: one per part (pixels joined by a side), largest first.

    Args:
        mask: ``(height, width)`` booleans.
        tolerance: the tolerance of ``simplify``, in pixels.
        relative: True to give the vertices relative to the image (rounded to 1e-6), False in pixels.

    Returns:
        The polygons; empty for a mask with no pixel set.
    """
    height, width = mask.shape
    outers: list[Ring] = []
    holes: list[Ring] = []
    for ring in trace(mask):
        (outers if ring_area(ring) > 0 else holes).append(ring)
    areas = [ring_area(ring) for ring in outers]
    bounds = np.array([[*np.min(ring, axis=0), *np.max(ring, axis=0)] for ring in outers]).reshape(-1, 4)
    owned: list[list[Ring]] = [[] for _ in outers]
    for hole in holes:
        point = hole_point(hole)
        near = np.flatnonzero(
            (bounds[:, 0] < point[0])
            & (point[0] < bounds[:, 2])
            & (bounds[:, 1] < point[1])
            & (point[1] < bounds[:, 3])
        )
        around = [int(index) for index in near if inside(point, outers[index])]
        if around:
            owned[min(around, key=lambda index: areas[index])].append(hole)
    found: list[tuple[float, Polygon]] = []
    for index, ring in enumerate(outers):
        rings = [simplify(item, tolerance) for item in (ring, *owned[index])]
        if relative:
            rings = [
                tuple((round(x / width, DIGITS), round(y / height, DIGITS)) for x, y in item)
                for item in rings
            ]
        found.append((areas[index], Polygon(rings[0], tuple(rings[1:]))))
    found.sort(key=lambda item: -item[0])
    return [polygon for _, polygon in found]
