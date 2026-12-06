"""Polygons and masks of a label: checking the geometry, turning one into the other, run-length and PNG.

The ``segmentation`` annotation type keeps two kinds of item in ``objects`` (see ``labels.py``)::

    {"id": "o1", "kind": "polygon", "class": "c003", "points": [[0.1, 0.2], [0.4, 0.2], [0.3, 0.6]],
     "holes": [[[0.2, 0.3], [0.3, 0.3], [0.25, 0.4]]], "source": "human", "at": "2026-12-01T10:00:00+00:00"}
    {"id": "o2", "kind": "mask", "class": "c005", "png": "masks/a1b2c3d4e5f60718/o2-3f9a1c2b.png",
     "bbox": [0.5, 0.1, 0.2, 0.3], "area": 0.031, "source": "human", "at": "2026-12-01T10:00:00+00:00"}

- A **polygon** has its vertices relative to the image (0 to 1, origin at the top left), like a box; ``holes``
  (only when there are) are rings cut out of it. Vertices are clamped to the image and rounded to 1e-6.
- A **mask** is a 1-bit PNG of the size of the image, one file per object (``mask_files.py``). Its name ends
  with a hash of its pixels, so a changed mask is a new file and the label file never points at a half-written
  one. ``bbox`` and ``area`` (the share of the pixels of the image) let a list show and count it without
  reading the PNG. A client sends a mask as run-length (``rle_decode``) or as a PNG (``decode_png``).

Pixels are filled by their centre: pixel ``(row, col)`` covers ``[col, col + 1) x [row, row + 1)`` in pixel
units and belongs to a polygon when its centre ``(col + 0.5, row + 0.5)`` is inside, with the even-odd rule
(so a hole is a ring inside the outer ring). ``mask_to_polygons`` follows the edges of the pixels, so the
polygons of a mask fill exactly that mask again before ``simplify`` removes the vertices closer than the
tolerance to the outline (Douglas-Peucker). Pixels that touch only by a corner are separate parts.

Run-length is the uncompressed RLE of COCO: ``{"size": [height, width], "counts": [...]}``, runs over the
pixels in column-major order, starting with a run of background (0 when the first pixel is set).

A semantic type reads its objects as regions: ``class_map`` paints the objects in order, so where two
overlap the later one wins and each pixel has one class.
"""

import hashlib
import io
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image, UnidentifiedImageError

from continuous_learning.core.errors import MaskInvalid, MaskTooLarge, ShapeDegenerate, ShapeInvalid
from continuous_learning.core.storage import JsonObject
from continuous_learning.labeling.boxes import CORRECTED, FROM_MODEL, next_id
from continuous_learning.labeling.mask_files import relative_path, resolve

HUMAN = "human"
IMPORT = "import"  # ``via`` of an object that came with an imported dataset
POLYGON = "polygon"
MASK = "mask"
SHAPE_KINDS: frozenset[str] = frozenset({POLYGON, MASK})
DIGITS = 6  # relative coordinates are rounded to 1e-6, as boxes are
POINTS_MAX = 10_000  # vertices of one ring
HOLES_MAX = 500  # holes of one polygon
MASK_BYTES_MAX = 16 * 1024 * 1024  # a PNG sent for one mask
MASK_TO_POLYGON_TOLERANCE = 0.5  # pixels: the default of ``mask_to_polygons``
TOLERANCE_MAX = 20.0  # pixels: the largest tolerance a request may ask for
HASH_LENGTH = 8  # hex digits of the pixels' hash in the name of a mask file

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


@dataclass(frozen=True)
class ShapeInput:
    """A polygon or a mask as the client sends it.

    Attributes:
        shape_id: the id of the object in the label, or None for a new object.
        class_id: the stable class id.
        kind: ``polygon`` or ``mask``.
        points: the vertices of a polygon as sent (``[[x, y], ...]`` relative to the image).
        holes: the rings cut out of a polygon, as sent.
        mask: the pixels of a new or changed mask; None keeps the stored file of the mask with this id.
        source: the provenance of a new object.
        via: ``import`` for an object that came with an imported dataset, else None.
    """

    shape_id: str | None
    class_id: str
    kind: str
    points: object = None
    holes: object = ()
    mask: Mask | None = None
    source: str = HUMAN
    via: str | None = None


@dataclass(frozen=True)
class MergedShapes:
    """What ``merge_shapes`` gives: the stored objects and the mask files to write before the label.

    Attributes:
        objects: the objects of the label after the edit.
        files: the PNG of each new mask file by name (``shapes.mask_name``).
    """

    objects: tuple[JsonObject, ...]
    files: dict[str, bytes]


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
        ShapeDegenerate: if fewer than three vertices are left, or the ring has less than one pixel of area.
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
    if len(ring) < 3 or abs(ring_area([(x * width, y * height) for x, y in ring])) < 1.0:
        raise ShapeDegenerate(index)
    return tuple(ring)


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


def iou(first: Mask, second: Mask) -> float:
    """Give the intersection over union of two masks of the same size.

    Args:
        first: booleans.
        second: booleans of the same shape.

    Returns:
        The share of the union that both have; 1.0 when both are empty.
    """
    union = int(np.count_nonzero(first | second))
    if union == 0:
        return 1.0
    return int(np.count_nonzero(first & second)) / union


def rle_encode(mask: Mask) -> JsonObject:
    """Turn a mask into the uncompressed run-length of COCO.

    Args:
        mask: ``(height, width)`` booleans.

    Returns:
        ``{"size": [height, width], "counts": [...]}``, runs in column-major order, the first of background.
    """
    height, width = mask.shape
    flat = np.asarray(mask, dtype=bool).ravel(order="F")
    if not flat.size:
        return {"size": [height, width], "counts": []}
    change = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    counts = np.diff(np.concatenate(([0], change, [flat.size]))).tolist()
    if flat[0]:
        counts = [0, *counts]
    return {"size": [height, width], "counts": counts}


def rle_decode(rle: object, width: int, height: int, index: int = 0) -> Mask:
    """Read the uncompressed run-length of COCO into a mask of the image.

    Args:
        rle: ``{"size": [height, width], "counts": [...]}`` as sent.
        width: the width of the image in pixels.
        height: the height of the image in pixels.
        index: the position of the object in the request (for the error).

    Returns:
        ``(height, width)`` booleans.

    Raises:
        MaskInvalid: if the size is not the size of the image or the runs are not non-negative integers that
            add up to its pixels.
    """
    if not isinstance(rle, Mapping):
        raise MaskInvalid(index)
    counts = rle.get("counts")
    if list(rle.get("size") or []) != [height, width] or not isinstance(counts, Sequence):
        raise MaskInvalid(index)
    if isinstance(counts, str) or not all(type(item) is int and item >= 0 for item in counts):
        raise MaskInvalid(index)
    if sum(counts) != width * height:
        raise MaskInvalid(index)
    values = np.zeros(len(counts), dtype=bool)
    values[1::2] = True
    decoded: Mask = np.repeat(values, counts).reshape((height, width), order="F")
    return decoded


def encode_png(mask: Mask) -> bytes:
    """Write a mask as a 1-bit PNG.

    Args:
        mask: ``(height, width)`` booleans.

    Returns:
        The bytes of the PNG.
    """
    buffer = io.BytesIO()
    Image.fromarray(np.asarray(mask, dtype=bool)).convert("1").save(buffer, format="PNG", optimize=True)
    return buffer.getvalue()


def decode_png(data: bytes, width: int, height: int, index: int = 0) -> Mask:
    """Read a PNG sent for a mask: any pixel that is not black (and not transparent) is set.

    Args:
        data: the bytes of the file.
        width: the width of the image in pixels.
        height: the height of the image in pixels.
        index: the position of the object in the request (for the error).

    Returns:
        ``(height, width)`` booleans.

    Raises:
        MaskTooLarge: if the file is larger than ``MASK_BYTES_MAX``.
        MaskInvalid: if it is not a PNG of the size of the image.
    """
    if len(data) > MASK_BYTES_MAX:
        raise MaskTooLarge(index)
    try:
        with Image.open(io.BytesIO(data)) as image:
            if image.format != "PNG" or image.size != (width, height):
                raise MaskInvalid(index)
            image.load()
            return pixels_set(image)
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as error:
        raise MaskInvalid(index) from error


def pixels_set(image: Image.Image) -> Mask:
    """Tell which pixels of an image are set: not black, and not transparent when it has transparency.

    Args:
        image: the opened image.

    Returns:
        ``(height, width)`` booleans.
    """
    if image.mode == "P":
        image = image.convert("RGBA")
    array = np.asarray(image)
    if array.ndim == 2:
        mask: Mask = array != 0
        return mask
    channels = array.shape[2]
    if channels in (2, 4):
        colour = array[:, :, : channels - 1]
        visible: Mask = (array[:, :, channels - 1] != 0) & np.any(colour != 0, axis=2)
        return visible
    lit: Mask = np.any(array != 0, axis=2)
    return lit


def mask_name(object_id: str, mask: Mask) -> str:
    """Name the PNG file of a mask: the object id and a hash of its pixels.

    Args:
        object_id: the id of the object.
        mask: its pixels.

    Returns:
        ``<object_id>-<hash>.png``; the same pixels always give the same name.
    """
    packed = np.packbits(np.asarray(mask, dtype=bool), axis=None).tobytes()
    digest = hashlib.sha256(f"{mask.shape[0]}x{mask.shape[1]}:".encode() + packed).hexdigest()
    return f"{object_id}-{digest[:HASH_LENGTH]}.png"


def mask_extent(mask: Mask) -> tuple[list[float], float]:
    """Give the box around the set pixels of a mask and the share of the image they cover.

    Args:
        mask: ``(height, width)`` booleans with at least one pixel set.

    Returns:
        ``[x, y, width, height]`` relative to the image and the area (0 to 1), rounded to 1e-6.
    """
    height, width = mask.shape
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    bbox = [
        round(int(cols[0]) / width, DIGITS),
        round(int(rows[0]) / height, DIGITS),
        round((int(cols[-1]) + 1 - int(cols[0])) / width, DIGITS),
        round((int(rows[-1]) + 1 - int(rows[0])) / height, DIGITS),
    ]
    return bbox, round(int(np.count_nonzero(mask)) / mask.size, DIGITS)


def polygon_of(item: JsonObject) -> Polygon:
    """Read the polygon of a stored object.

    Args:
        item: an object of kind ``polygon``.

    Returns:
        Its polygon, relative to the image.
    """
    points = tuple((float(x), float(y)) for x, y in item.get("points", []))
    holes = tuple(tuple((float(x), float(y)) for x, y in ring) for ring in item.get("holes", []))
    return Polygon(points, holes)


def shape_dataset_item(
    project_dir: Path, image_id: str, objects: Sequence[JsonObject], complete: bool, absent: Sequence[str]
) -> JsonObject | None:
    """Build the line of the dataset view of one image for a family of masks (docs/models/README.md 2.4).

    Every polygon and mask of the label is part of the support (a reference lives apart and is never read
    here). A mask carries the absolute path of its PNG, so the worker never opens the project folder. An image
    with no object, no ``complete`` and no ``absent`` is unknown: it is not in the view, so it is never a
    negative.

    Args:
        project_dir: the folder of the project.
        image_id: the image id.
        objects: the objects of its label.
        complete: the ``complete`` mark of its label.
        absent: the classes marked "not here".

    Returns:
        ``{"image_id", "objects", "absent", "complete"}`` with ``{kind, class, points, holes}`` per polygon
        and ``{kind, class, png}`` per mask, or None for an unknown image. A mask whose file is not where the
        label says is left out and the image loses ``complete`` (its object would become background).
    """
    kept: list[JsonObject] = []
    whole = complete
    for item in objects:
        kind = item.get("kind")
        if kind == POLYGON:
            kept.append(
                {
                    "kind": POLYGON,
                    "class": str(item["class"]),
                    "points": [list(point) for point in item.get("points", [])],
                    "holes": [[list(point) for point in ring] for ring in item.get("holes", [])],
                }
            )
        elif kind == MASK:
            path = resolve(project_dir, image_id, str(item.get("png", "")))
            if path is None or not path.is_file():
                whole = False
                continue
            kept.append({"kind": MASK, "class": str(item["class"]), "png": str(path)})
    if not kept and not whole and not absent:
        return None
    return {"image_id": image_id, "objects": kept, "absent": list(absent), "complete": whole}


def shape_counts(objects: Sequence[JsonObject]) -> tuple[tuple[str, int], ...]:
    """Count the polygons and masks of each class.

    Args:
        objects: the objects of a label.

    Returns:
        ``(class id, number of objects)`` in the order the classes first appear.
    """
    counts: dict[str, int] = {}
    for item in objects:
        if item.get("kind") in SHAPE_KINDS:
            class_id = str(item.get("class"))
            counts[class_id] = counts.get(class_id, 0) + 1
    return tuple(counts.items())


def class_map(layers: Sequence[tuple[int, Mask]], width: int, height: int) -> NDArray[np.int32]:
    """Paint the objects of a semantic type into one class per pixel: a later object wins where they overlap.

    Args:
        layers: ``(class number, mask)`` of each object, in the order of the label (numbers from 1).
        width: the width of the image in pixels.
        height: the height of the image in pixels.

    Returns:
        ``(height, width)`` class numbers, 0 where no object is.
    """
    painted = np.zeros((height, width), dtype=np.int32)
    for number, mask in layers:
        painted[mask] = number
    return painted


def shape_geometry(
    item: ShapeInput,
    index: int,
    shape_id: str,
    old: JsonObject | None,
    image_id: str,
    width: int,
    height: int,
) -> tuple[JsonObject, tuple[str, bytes] | None]:
    """Check the geometry of one object a client sent and give its stored keys.

    Args:
        item: the object as sent.
        index: its position in the request (for the errors).
        shape_id: its id.
        old: the stored object with that id, or None.
        image_id: the image id (the folder of the mask files).
        width: the width of the image in pixels.
        height: the height of the image in pixels.

    Returns:
        ``points`` (and ``holes``) of a polygon, or ``png``, ``bbox`` and ``area`` of a mask; and the mask
        file to write (name and bytes), None when no file is new.

    Raises:
        ShapeInvalid: if the kind is unknown, a polygon is not pairs of numbers or has too many holes, or a
            mask without pixels is not a stored mask of that id.
        ShapeDegenerate: if the object has no area.
        MaskInvalid: if the pixels of a mask are not of the size of the image.
    """
    if item.kind == POLYGON:
        holes = item.holes
        if not isinstance(holes, Sequence) or isinstance(holes, str) or len(holes) > HOLES_MAX:
            raise ShapeInvalid(index)
        ring = clean_ring(item.points, index, width, height)
        geometry: JsonObject = {"points": [list(point) for point in ring]}
        if holes:
            geometry["holes"] = [
                [list(point) for point in clean_ring(hole, index, width, height)] for hole in holes
            ]
        return geometry, None
    if item.kind != MASK:
        raise ShapeInvalid(index)
    if item.mask is None:
        if old is None or old.get("kind") != MASK:
            raise ShapeInvalid(index)
        return {key: old[key] for key in ("png", "bbox", "area") if key in old}, None
    if item.mask.shape != (height, width):
        raise MaskInvalid(index)
    if not item.mask.any():
        raise ShapeDegenerate(index)
    name = mask_name(shape_id, item.mask)
    bbox, area = mask_extent(item.mask)
    geometry = {"png": relative_path(image_id, name), "bbox": bbox, "area": area}
    if old is not None and old.get("png") == geometry["png"]:
        return geometry, None
    return geometry, (name, encode_png(item.mask))


def merge_shapes(
    stored: Sequence[JsonObject],
    incoming: Sequence[ShapeInput],
    image_id: str,
    width: int,
    height: int,
    stamp: str,
) -> MergedShapes:
    """Turn the polygons and masks a client sent into the stored objects of the image.

    An object whose id the label already has keeps its provenance, its time and its ``from`` when nothing
    changed; when its class or geometry changed, an object a person made stays ``human`` (or ``corrected``)
    and one that came from a model (``confirmed`` or ``accepted_batch``) becomes ``corrected``. A new object
    (no id gets the next ``o<n>``) is stored with the provenance sent. Objects of another kind are kept.

    Args:
        stored: the objects of the label now.
        incoming: every polygon and mask of the image after the edit, in display (and paint) order.
        image_id: the image id.
        width: the width of the image in pixels.
        height: the height of the image in pixels.
        stamp: the time of the write.

    Returns:
        The objects (those of other kinds first, then the shapes in the order sent) and the mask files to
        write.

    Raises:
        ShapeInvalid: if an id is used twice or an object is not valid.
        ShapeDegenerate: if an object has no area.
        MaskInvalid: if a mask is not of the size of the image.
    """
    before = {str(item["id"]): item for item in stored if item.get("kind") in SHAPE_KINDS and "id" in item}
    others = [item for item in stored if item.get("kind") not in SHAPE_KINDS]
    seen: set[str] = set()
    for index, item in enumerate(incoming):
        if item.shape_id is not None and (item.shape_id in seen or not item.shape_id):
            raise ShapeInvalid(index)
        seen.add(item.shape_id or "")
    taken = set(before) | seen | {str(item.get("id")) for item in others}
    shapes: list[JsonObject] = []
    files: dict[str, bytes] = {}
    for index, item in enumerate(incoming):
        old = before.get(item.shape_id) if item.shape_id is not None else None
        shape_id = item.shape_id
        if shape_id is None:
            shape_id = next_id(taken)
            taken.add(shape_id)
        geometry, written = shape_geometry(item, index, shape_id, old, image_id, width, height)
        if written is not None:
            files[written[0]] = written[1]
        made: JsonObject = {"id": shape_id, "kind": item.kind, "class": item.class_id, **geometry}
        if old is None:
            made.update({"source": item.source, "at": stamp})
            if item.via is not None:
                made["via"] = item.via
            shapes.append(made)
            continue
        same = all(old.get(key) == value for key, value in made.items()) and (
            "holes" in made or "holes" not in old
        )
        if same:
            shapes.append(dict(old))
            continue
        source = str(old.get("source"))
        made.update({"source": CORRECTED if source in FROM_MODEL else source, "at": stamp})
        if "from" in old:
            made["from"] = old["from"]
        shapes.append(made)
    return MergedShapes((*others, *shapes), files)


def mask_paths(objects: Sequence[JsonObject]) -> set[str]:
    """Collect the mask files some objects point at.

    Args:
        objects: stored objects (labels, suggestions or a reference).

    Returns:
        The ``png`` of every object that has one, and the ``png`` its ``from`` keeps (the suggestion an answer
        was made from, which Undo gives back).
    """
    found = {str(item["png"]) for item in objects if isinstance(item.get("png"), str)}
    for item in objects:
        origin = item.get("from")
        if isinstance(origin, dict) and isinstance(origin.get("png"), str):
            found.add(str(origin["png"]))
    return found


def kept_shape(item: JsonObject) -> ShapeInput:
    """Give a stored polygon or mask as the client would send it unchanged.

    Args:
        item: a stored object of kind ``polygon`` or ``mask``.

    Returns:
        The input: the vertices of a polygon, no pixels for a mask (its file stays).
    """
    kind = str(item.get("kind"))
    if kind == POLYGON:
        return ShapeInput(
            str(item["id"]), str(item["class"]), kind, points=item.get("points"), holes=item.get("holes", ())
        )
    return ShapeInput(str(item["id"]), str(item["class"]), kind)


def shape_signature(objects: Sequence[JsonObject]) -> tuple[tuple[str, str, str], ...]:
    """Make the polygons and masks among some objects comparable, whatever their ids and provenance.

    Args:
        objects: stored objects (a label or a reference).

    Returns:
        ``(class, kind, geometry)`` of each polygon and mask, sorted: the vertices and holes of a polygon, the
        content hash in the file name of a mask.
    """
    found: list[tuple[str, str, str]] = []
    for item in objects:
        kind = item.get("kind")
        if kind == POLYGON:
            geometry = repr((item.get("points"), item.get("holes", [])))
        elif kind == MASK:
            geometry = str(item.get("png", "")).rsplit("-", 1)[-1]
        else:
            continue
        found.append((str(item.get("class")), str(kind), geometry))
    return tuple(sorted(found))


def as_reference(objects: Sequence[JsonObject]) -> tuple[JsonObject, ...]:
    """Keep the polygons and masks of some objects as a reference: what the dataset says, no provenance.

    Args:
        objects: stored objects.

    Returns:
        Each polygon and mask without ``source``, ``at``, ``via`` and ``from`` (its mask file stays the same).
    """
    dropped = {"source", "at", "via", "from"}
    return tuple(
        {key: value for key, value in item.items() if key not in dropped}
        for item in objects
        if item.get("kind") in SHAPE_KINDS
    )


def as_imported(objects: Sequence[JsonObject], stamp: str) -> tuple[JsonObject, ...]:
    """Turn the polygons and masks of a reference into objects of a label that came with an import.

    Args:
        objects: the objects of a reference.
        stamp: the time of the change.

    Returns:
        Each polygon and mask with ``source: human``, ``via: import`` and the time.
    """
    return tuple({**item, "source": HUMAN, "at": stamp, "via": IMPORT} for item in as_reference(objects))
