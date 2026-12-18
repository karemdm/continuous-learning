"""The files of an export with polygons and masks: COCO, YOLO-seg, CVAT XML, LabelMe and mask PNG.

Like ``boxes.py``, every function takes the images already placed in the export (``ShapeImage``: the
file name, its size and its shapes) and the classes of the annotation type, and returns the text of the
file to write. The folder layout, the copying and the rollback are those of ``dataset_export.py``.

Layout of an export (``images/`` holds the originals, flat, with the names they were imported with)::

    coco   annotations.json            images, annotations (``segmentation``, ``bbox``, ``area`` in pixels),
                                       categories (ids from 1)
    yolo   labels/<stem>.txt           one line ``class x1 y1 x2 y2 ...`` (relative) per polygon; classes.txt,
                                       data.yaml
    cvat   annotations.xml             CVAT for images 1.1: ``<polygon>`` in pixels, ``<mask>`` otherwise
    masks  masks/<stem>.png            a type of regions: the class of each pixel (value 0 is the background);
                                       a type of instances: the id of the object of each pixel (0 is none)
           classes.txt                 ``background`` and the classes: line n names the value n (regions)
           instances.json              instances only: the class of each id of each PNG
    mask_classes  masks/<class>/<stem>.png   one binary PNG (0 and 255) per class and image: the pixels of
                                       all its objects; classes.txt as above

How a shape is written:

- **COCO**: a polygon without holes is a ``segmentation`` of one polygon in pixels; a polygon with holes and
  a mask are an uncompressed run-length (``{"size": [height, width], "counts": [...]}``, which the COCO API
  reads too), so the holes survive. ``iscrowd`` is 0: the import takes an object, not a crowd.
- **YOLO-seg** has only outlines: a mask is traced along the edges of its pixels (a line per part) and
  simplified with the largest tolerance of ``OUTLINE_TOLERANCES`` whose outline still fills the mask with an
  IoU of at least ``OUTLINE_IOU`` (``exact`` keeps every edge of the pixels), and the holes of a polygon or
  a mask are joined to the outer ring by a seam, which fills the same pixels again when it is read back.
  Several parts of a mask become several lines.

- **CVAT XML**: a polygon without holes is a ``<polygon points="x,y;...">`` in pixels; a polygon with holes
  and a mask are a ``<mask>``: the runs of the pixels inside their bounding box, row by row, the first of
  background (CVAT has no polygon with a hole). The shapes keep their order in the file, which is the
  order the import paints overlapping regions in.
- **Mask PNG** has no outlines: every shape becomes pixels. A type of regions gives one PNG per image where a
  pixel is its class (the later object wins where two overlap, as the type reads its objects); a type of
  instances gives the id of the object (``1`` to ``65535``, the later object winning where two overlap, which
  is why ``mask_classes`` or COCO keep overlaps better) and ``instances.json`` says the class of each id. The
  PNG is 8 bits, or 16 when a value does not fit. ``mask_classes`` writes the union of the pixels of each
  class in a folder of its own, the layout of one binary mask per class.

The formats read back by the import (``importing/shape_*.py``): exporting and importing again gives the same
pixels. Shapes kept as a reference to measure are never exported: they are not the labels of the project. An
image nobody labelled has no label file in YOLO and is not listed in COCO or CVAT (an import would read it as
one without objects).
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from continuous_learning.core.errors import AppError
from continuous_learning.core.errors_projects import DamagedFile
from continuous_learning.labeling.shapes.geometry import Mask, Polygon, Ring, mask_to_polygons, rasterize
from continuous_learning.labeling.shapes.mask_pixels import decode_png
from continuous_learning.labeling.shapes.shapes import MASK

COCO = "coco"
YOLO = "yolo"
CVAT = "cvat"
CVAT_FILE = "annotations.xml"
LABELME = "labelme"
LABELME_FOLDER = "annotations"
MASKS = "masks"
MASK_CLASSES = "mask_classes"
FORMATS: tuple[str, ...] = (COCO, YOLO, CVAT, MASKS, MASK_CLASSES, LABELME)
# The outputs of an export: each object, or the class of each pixel (the later object winning an overlap)
INSTANCE = "instance"
SEMANTIC = "semantic"
OUTPUTS: tuple[str, ...] = (INSTANCE, SEMANTIC)
# The formats that write each output (``masks`` writes the id of the object or the class of each pixel)
OUTPUT_FORMATS: dict[str, tuple[str, ...]] = {
    INSTANCE: (COCO, YOLO, CVAT, MASKS, LABELME),
    SEMANTIC: (MASKS, MASK_CLASSES),
}
STEM_FORMATS: frozenset[str] = frozenset(
    {YOLO, MASKS, MASK_CLASSES, LABELME}
)  # the files are named after the stem
COCO_FILE = "annotations.json"
MASKS_FOLDER = "masks"
CLASSES_FILE = "classes.txt"
INSTANCES_FILE = "instances.json"
BACKGROUND = "background"
BYTE_MAX = 255
WORD_MAX = 65_535
# Tolerances (pixels) tried, largest first, when a mask is written as outlines; 0 keeps every pixel edge
OUTLINE_TOLERANCES: tuple[float, ...] = (2.0, 1.5, 1.0, 0.75, 0.5, 0.0)
OUTLINE_IOU = 0.99  # the least IoU between a simplified outline, filled again, and its mask
ON = 255


@dataclass(frozen=True)
class ShapeItem:
    """One polygon or mask of an image.

    Attributes:
        class_number: the position of its class in the classes (from 0).
        kind: ``polygon`` or ``mask``.
        points: the outer ring of a polygon, relative to the image.
        holes: the rings cut out of a polygon, relative to the image.
        png: the file of a mask (None for a polygon, or for a mask whose path was not valid).
        flags: the flags that are on (a polygon only).
        exact: True to write the outline of a mask along every edge of its pixels, without simplifying.
    """

    class_number: int
    kind: str
    points: Ring = ()
    holes: tuple[Ring, ...] = ()
    png: Path | None = None
    flags: frozenset[str] = frozenset()
    exact: bool = False


@dataclass(frozen=True)
class ShapeImage:
    """An image of the export with its shapes.

    Attributes:
        name: the file name in ``images/`` (also what the annotation files call it).
        width: the width of the image in pixels.
        height: the height of the image in pixels.
        shapes: the polygons and masks of its label, in order.
        labeled: True when the image has a label (a shape, ``complete`` or ``absent``).
        complete: True when every object of the image is drawn.
    """

    name: str
    width: int
    height: int
    shapes: Sequence[ShapeItem] = field(default_factory=tuple)
    labeled: bool = False
    complete: bool = False


def shape_mask(item: ShapeItem, width: int, height: int) -> Mask:
    """Give the pixels of a shape.

    Args:
        item: the polygon or mask.
        width: the width of the image in pixels.
        height: the height of the image in pixels.

    Returns:
        ``(height, width)`` booleans: the file of a mask, or a polygon filled with its holes cut out.

    Raises:
        DamagedFile: if the file of a mask is missing or is not a mask of the size of the image.
    """
    if item.kind != MASK:
        rings = [item.points, *item.holes]
        return rasterize([[(x * width, y * height) for x, y in ring] for ring in rings], width, height)
    if item.png is None:
        raise DamagedFile(Path("mask"))
    try:
        return decode_png(item.png.read_bytes(), width, height)
    except (OSError, AppError) as error:
        raise DamagedFile(item.png) from error


def _seam(outer: Ring, hole: Ring) -> Ring:
    """Join a hole to an outer ring by a seam between their two nearest vertices.

    Args:
        outer: the ring to cut the hole out of.
        hole: the hole.

    Returns:
        One ring that walks the outer ring up to the nearest vertex, around the hole and back along the same
        seam; filled with the even-odd rule it covers the pixels of the outer ring without the hole.
    """
    outside = np.asarray(outer, dtype=float)
    inside = np.asarray(hole, dtype=float)
    distance = ((outside[:, None, :] - inside[None, :, :]) ** 2).sum(axis=2)
    first, second = np.unravel_index(int(np.argmin(distance)), distance.shape)
    at, to = int(first), int(second)
    return (*outer[: at + 1], *hole[to:], *hole[:to], hole[to], *outer[at:])


def mask_outlines(mask: Mask, exact: bool = False) -> list[Polygon]:
    """Trace a mask into polygons with the largest tolerance that keeps its pixels.

    Args:
        mask: ``(height, width)`` booleans.
        exact: True to keep every edge of the pixels (no simplifying).

    Returns:
        The polygons of ``mask_to_polygons`` (relative to the image), traced with the largest tolerance of
        ``OUTLINE_TOLERANCES`` whose polygons, filled again, cover the mask with an IoU of ``OUTLINE_IOU`` or
        more; with no tolerance when ``exact`` or when none does.
    """
    height, width = mask.shape
    area = int(mask.sum())
    for tolerance in () if exact or not area else OUTLINE_TOLERANCES[:-1]:
        polygons = mask_to_polygons(mask, tolerance)
        rings = [ring for polygon in polygons for ring in (polygon.points, *polygon.holes)]
        filled = rasterize([[(x * width, y * height) for x, y in ring] for ring in rings], width, height)
        common = int((filled & mask).sum())
        if common / (area + int(filled.sum()) - common) >= OUTLINE_IOU:
            return polygons
    return mask_to_polygons(mask, 0.0)


def outlines(item: ShapeItem, width: int, height: int) -> list[Ring]:
    """Give the rings that draw a shape when filled with the even-odd rule.

    Args:
        item: the polygon or mask.
        width: the width of the image in pixels.
        height: the height of the image in pixels.

    Returns:
        One ring for a polygon, one per part for a mask (traced with ``mask_outlines``: simplified while the
        outline keeps the pixels, or along every edge of the pixels when the item is ``exact``); the holes are
        joined to their outer ring by a seam.

    Raises:
        DamagedFile: if the file of a mask cannot be read.
    """
    if item.kind == MASK:
        parts = [
            (polygon.points, polygon.holes)
            for polygon in mask_outlines(shape_mask(item, width, height), item.exact)
        ]
    else:
        parts = [(item.points, item.holes)]
    found = []
    for outer, holes in parts:
        ring = outer
        for hole in holes:
            ring = _seam(ring, hole)
        found.append(ring)
    return found


def multipart_count(image: ShapeImage) -> int:
    """Count the masks of an image that YOLO-seg writes as more than one line.

    Args:
        image: the image.

    Returns:
        The number of masks made of several parts: each comes back from a YOLO file as one object per part.

    Raises:
        DamagedFile: if the file of a mask cannot be read.
    """
    return sum(
        1
        for item in image.shapes
        if item.kind == MASK and len(mask_to_polygons(shape_mask(item, image.width, image.height), 0.0)) > 1
    )


def overlap_count(image: ShapeImage) -> int:
    """Count the objects of an image that lose pixels in the PNG of object ids.

    Args:
        image: the image.

    Returns:
        The number of objects that share a pixel with a later one, which is painted over them.

    Raises:
        DamagedFile: if the file of a mask cannot be read.
    """
    later: Mask | None = None
    lost = 0
    for item in reversed(image.shapes):
        mask = shape_mask(item, image.width, image.height)
        if later is not None and bool((mask & later).any()):
            lost += 1
        later = mask if later is None else later | mask
    return lost
