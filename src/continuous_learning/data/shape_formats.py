"""The files of an export with polygons and masks: COCO and YOLO-seg, built from the shapes of each image.

Like ``box_formats.py``, every function takes the images already placed in the export (``ShapeImage``: the
file name, its size and its shapes) and the classes of the annotation type, and returns the text of the
file to write. The folder layout, the copying and the rollback are those of ``dataset_export.py``.

Layout of an export (``images/`` holds the originals, flat, with the names they were imported with)::

    coco   annotations.json            images, annotations (``segmentation``, ``bbox``, ``area`` in pixels),
                                       categories (ids from 1)
    yolo   labels/<stem>.txt           one line ``class x1 y1 x2 y2 ...`` (relative) per polygon; classes.txt,
                                       data.yaml

How a shape is written:

- **COCO**: a polygon without holes is a ``segmentation`` of one polygon in pixels; a polygon with holes and
  a mask are an uncompressed run-length (``{"size": [height, width], "counts": [...]}``, which the COCO API
  reads too), so the holes survive. ``iscrowd`` is 0: the import takes an object, not a crowd.
- **YOLO-seg** has only outlines: a mask is traced along the edges of its pixels (a line per part) and the
  holes of a polygon or a mask are joined to the outer ring by a seam, which fills the same pixels again when
  it is read back. Several parts of a mask become several lines.

The formats read back by the import (``importing/shape_*.py``): exporting and importing again gives the same
pixels. Shapes kept as a reference to measure are never exported: they are not the labels of the project. An
image nobody labelled has no label file in YOLO, no annotation in COCO.
"""

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

import numpy as np

from continuous_learning.core.errors import AppError, DamagedFile
from continuous_learning.data.box_formats import RELATIVE_DIGITS, YOLO_LABELS, number, pixels
from continuous_learning.labeling.shapes import (
    MASK,
    Mask,
    Ring,
    decode_png,
    mask_to_polygons,
    rasterize,
    ring_area,
    rle_encode,
)
from continuous_learning.projects.projects import ProjectClass

COCO = "coco"
YOLO = "yolo"
FORMATS: tuple[str, ...] = (COCO, YOLO)
COCO_FILE = "annotations.json"


@dataclass(frozen=True)
class ShapeItem:
    """One polygon or mask of an image.

    Attributes:
        class_number: the position of its class in the classes (from 0).
        kind: ``polygon`` or ``mask``.
        points: the outer ring of a polygon, relative to the image.
        holes: the rings cut out of a polygon, relative to the image.
        png: the file of a mask (None for a polygon, or for a mask whose path was not valid).
    """

    class_number: int
    kind: str
    points: Ring = ()
    holes: tuple[Ring, ...] = ()
    png: Path | None = None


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


def _flat(ring: Ring, width: int, height: int) -> list[float]:
    """Write a ring as ``x1, y1, x2, y2, ...`` in pixels.

    Args:
        ring: the vertices, relative to the image.
        width: the width of the image in pixels.
        height: the height of the image in pixels.

    Returns:
        The coordinates, rounded to ``PIXEL_DIGITS``.
    """
    return [pixels(value * size) for x, y in ring for value, size in ((x, width), (y, height))]


def _coco_annotation(item: ShapeItem, width: int, height: int) -> dict[str, object]:
    """Build the geometry of one annotation: ``segmentation``, ``bbox`` and ``area`` in pixels.

    Args:
        item: the polygon or mask.
        width: the width of the image in pixels.
        height: the height of the image in pixels.

    Returns:
        The three keys; a polygon without holes is a list of one polygon, anything else a run-length.

    Raises:
        DamagedFile: if the file of a mask cannot be read.
    """
    if item.kind != MASK and not item.holes:
        flat = _flat(item.points, width, height)
        xs, ys = flat[0::2], flat[1::2]
        box = [min(xs), min(ys), pixels(max(xs) - min(xs)), pixels(max(ys) - min(ys))]
        area = abs(ring_area([(x, y) for x, y in zip(xs, ys, strict=True)]))
        return {"segmentation": [flat], "bbox": box, "area": pixels(area)}
    mask = shape_mask(item, width, height)
    rows, cols = np.nonzero(mask)
    if not len(rows):
        box = [0, 0, 0, 0]
    else:
        box = [
            int(cols.min()),
            int(rows.min()),
            int(cols.max()) + 1 - int(cols.min()),
            int(rows.max()) + 1 - int(rows.min()),
        ]
    return {"segmentation": rle_encode(mask), "bbox": box, "area": int(np.count_nonzero(mask))}


def coco_text(images: Sequence[ShapeImage], classes: Sequence[ProjectClass], project: str) -> str:
    """Build ``annotations.json`` (COCO).

    Args:
        images: the images of the export, in order.
        classes: the classes of the annotation type; ``category_id`` is the position plus one.
        project: the name of the project (for the ``info`` block).

    Returns:
        The JSON text (UTF-8, indented). Every image is listed; an annotation is ``iscrowd: 0``.

    Raises:
        DamagedFile: if the file of a mask cannot be read.
    """
    listed: list[dict[str, object]] = []
    annotations: list[dict[str, object]] = []
    for position, image in enumerate(images, 1):
        listed.append({"id": position, "file_name": image.name, "width": image.width, "height": image.height})
        for item in image.shapes:
            annotations.append(
                {
                    "id": len(annotations) + 1,
                    "image_id": position,
                    "category_id": item.class_number + 1,
                    **_coco_annotation(item, image.width, image.height),
                    "iscrowd": 0,
                }
            )
    data = {
        "info": {"description": project},
        "images": listed,
        "annotations": annotations,
        "categories": [{"id": number_ + 1, "name": item.name} for number_, item in enumerate(classes)],
    }
    return json.dumps(data, ensure_ascii=False, indent=1) + "\n"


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


def yolo_lines(item: ShapeItem, width: int, height: int) -> list[str]:
    """Write the lines of a YOLO-seg label for one shape.

    Args:
        item: the polygon or mask.
        width: the width of the image in pixels.
        height: the height of the image in pixels.

    Returns:
        One line ``class x1 y1 ...`` per polygon: one for a polygon, one per part for a mask (traced with
        ``mask_to_polygons`` without simplifying, so the lines hold the edges of the pixels).

    Raises:
        DamagedFile: if the file of a mask cannot be read.
    """
    if item.kind == MASK:
        rings = [
            (polygon.points, polygon.holes)
            for polygon in mask_to_polygons(shape_mask(item, width, height), 0.0)
        ]
    else:
        rings = [(item.points, item.holes)]
    lines = []
    for outer, holes in rings:
        ring = outer
        for hole in holes:
            ring = _seam(ring, hole)
        values = (number(value, RELATIVE_DIGITS) for point in ring for value in point)
        lines.append(" ".join([str(item.class_number), *values]))
    return lines


def yolo_label(image: ShapeImage) -> str | None:
    """Build the label file of an image.

    Args:
        image: the image.

    Returns:
        The text (one line per polygon, empty for an image marked complete with no shape), or None when the
        image has no label file: nobody labelled it, or its label says nothing a YOLO file can say.

    Raises:
        DamagedFile: if the file of a mask cannot be read.
    """
    if image.shapes:
        return "".join(
            f"{line}\n" for item in image.shapes for line in yolo_lines(item, image.width, image.height)
        )
    return "" if image.complete else None


def label_path(image: ShapeImage) -> PurePosixPath:
    """Give where the YOLO label file of an image goes.

    Args:
        image: the image.

    Returns:
        ``labels/<stem>.txt`` (the stem of the image file).
    """
    return PurePosixPath(YOLO_LABELS, f"{PurePosixPath(image.name).stem}.txt")
