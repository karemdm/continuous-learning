"""The files of an export with polygons and masks: COCO, YOLO-seg, CVAT XML, LabelMe and mask PNG.

Like ``box_formats.py``, every function takes the images already placed in the export (``ShapeImage``: the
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
- **YOLO-seg** has only outlines: a mask is traced along the edges of its pixels (a line per part) and the
  holes of a polygon or a mask are joined to the outer ring by a seam, which fills the same pixels again when
  it is read back. Several parts of a mask become several lines.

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
image nobody labelled has no label file in YOLO, no annotation in COCO.
"""

import io
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from xml.etree import ElementTree

import numpy as np
from PIL import Image

from continuous_learning.core.errors import AppError
from continuous_learning.core.errors_labels import ShapeInvalid
from continuous_learning.core.errors_projects import DamagedFile
from continuous_learning.data.formats.boxes import (
    PIXEL_DIGITS,
    RELATIVE_DIGITS,
    cvat_attributes,
    cvat_document,
    cvat_xml,
    number,
    pixels,
)
from continuous_learning.labeling.boxes.boxes import FLAGS
from continuous_learning.labeling.checks.shape_checks import crossings
from continuous_learning.labeling.shapes.geometry import Mask, Ring, mask_to_polygons, rasterize, ring_area
from continuous_learning.labeling.shapes.mask_pixels import decode_png, rle_encode
from continuous_learning.labeling.shapes.shapes import MASK, class_map
from continuous_learning.projects.project_models import ProjectClass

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
    """

    class_number: int
    kind: str
    points: Ring = ()
    holes: tuple[Ring, ...] = ()
    png: Path | None = None
    flags: frozenset[str] = frozenset()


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
        The area of a polygon that crosses itself is the pixels it fills (even-odd), not the shoelace sum.

    Raises:
        DamagedFile: if the file of a mask cannot be read.
    """
    if item.kind != MASK and not item.holes:
        flat = _flat(item.points, width, height)
        xs, ys = flat[0::2], flat[1::2]
        box = [min(xs), min(ys), pixels(max(xs) - min(xs)), pixels(max(ys) - min(ys))]
        ring = [(x, y) for x, y in zip(xs, ys, strict=True)]
        if crossings(ring):
            # The lobes of a ring that crosses itself cancel in the shoelace sum: count the pixels it fills.
            area: float = int(np.count_nonzero(rasterize([ring], width, height)))
        else:
            area = abs(ring_area(ring))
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
        The JSON text (UTF-8, indented). Every image is listed; an annotation is ``iscrowd: 0``,
        with ``attributes`` for a polygon that has flags.

    Raises:
        DamagedFile: if the file of a mask cannot be read.
    """
    listed: list[dict[str, object]] = []
    annotations: list[dict[str, object]] = []
    for position, image in enumerate(images, 1):
        listed.append({"id": position, "file_name": image.name, "width": image.width, "height": image.height})
        for item in image.shapes:
            annotation: dict[str, object] = {
                "id": len(annotations) + 1,
                "image_id": position,
                "category_id": item.class_number + 1,
                **_coco_annotation(item, image.width, image.height),
                "iscrowd": 0,
            }
            if item.flags:
                annotation["attributes"] = {name: True for name in FLAGS if name in item.flags}
            annotations.append(annotation)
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


def outlines(item: ShapeItem, width: int, height: int) -> list[Ring]:
    """Give the rings that draw a shape when filled with the even-odd rule.

    Args:
        item: the polygon or mask.
        width: the width of the image in pixels.
        height: the height of the image in pixels.

    Returns:
        One ring for a polygon, one per part for a mask (traced with ``mask_to_polygons`` without simplifying,
        so the rings hold the edges of the pixels); the holes are joined to their outer ring by a seam.

    Raises:
        DamagedFile: if the file of a mask cannot be read.
    """
    if item.kind == MASK:
        parts = [
            (polygon.points, polygon.holes)
            for polygon in mask_to_polygons(shape_mask(item, width, height), 0.0)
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
    lines = []
    for ring in outlines(item, width, height):
        values = (number(value, RELATIVE_DIGITS) for point in ring for value in point)
        lines.append(" ".join([str(item.class_number), *values]))
    return lines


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


def classes_text(classes: Sequence[ProjectClass]) -> str:
    """Build ``classes.txt`` of a mask export: the background first, so line ``n`` names the value ``n``.

    Args:
        classes: the classes of the annotation type.

    Returns:
        ``background`` and then one name per line.
    """
    return "".join(f"{name}\n" for name in (BACKGROUND, *(item.name for item in classes)))


def _png(values: np.ndarray) -> bytes:
    """Write integers as a grey PNG, 8 bits when they fit and 16 otherwise.

    Args:
        values: ``(height, width)`` non-negative integers.

    Returns:
        The bytes of the file.
    """
    wide = int(values.max(initial=0)) > BYTE_MAX
    buffer = io.BytesIO()
    Image.fromarray(values.astype(np.uint16 if wide else np.uint8)).save(buffer, format="PNG", optimize=True)
    return buffer.getvalue()


def mask_stem(image: ShapeImage) -> str:
    """Give the stem the files of an image are named after.

    Args:
        image: the image.

    Returns:
        The stem of its file name.
    """
    return PurePosixPath(image.name).stem


def class_png(image: ShapeImage) -> tuple[PurePosixPath, bytes] | None:
    """Build the PNG of a type of regions: the class of each pixel.

    Args:
        image: the image.

    Returns:
        ``masks/<stem>.png`` and its bytes (value 0 is the background, ``n`` the class at position ``n - 1``),
        or None for an image nobody labelled.

    Raises:
        DamagedFile: if the file of a mask cannot be read.
    """
    if not (image.shapes or image.labeled):
        return None
    layers = [(item.class_number + 1, shape_mask(item, image.width, image.height)) for item in image.shapes]
    painted = class_map(layers, image.width, image.height)
    return PurePosixPath(MASKS_FOLDER, f"{mask_stem(image)}.png"), _png(painted)


def instance_png(image: ShapeImage) -> tuple[PurePosixPath, bytes, list[int]] | None:
    """Build the PNG of a type of instances: the id of the object of each pixel.

    Args:
        image: the image.

    Returns:
        ``masks/<stem>.png``, its bytes and the class number of each id (id ``n`` is the object at position
        ``n - 1``); None for an image nobody labelled.

    Raises:
        DamagedFile: if the file of a mask cannot be read.
        ShapeInvalid: if the image has more objects than a 16-bit PNG can number.
    """
    if not (image.shapes or image.labeled):
        return None
    if len(image.shapes) > WORD_MAX:
        raise ShapeInvalid(WORD_MAX)
    layers = [
        (number, shape_mask(item, image.width, image.height)) for number, item in enumerate(image.shapes, 1)
    ]
    painted = class_map(layers, image.width, image.height)
    path = PurePosixPath(MASKS_FOLDER, f"{mask_stem(image)}.png")
    return path, _png(painted), [item.class_number for item in image.shapes]


def instances_text(tables: dict[str, list[str]]) -> str:
    """Build ``instances.json``: the class of each id of each instance PNG.

    Args:
        tables: for each PNG (its path from the folder), the class name of each id in order (id ``n`` is the
            item at position ``n - 1``).

    Returns:
        The JSON text: ``{"masks/a.png": [{"id": 1, "class": "Cell"}, ...]}``.
    """
    data = {
        path: [{"id": number, "class": name} for number, name in enumerate(names, 1)]
        for path, names in tables.items()
    }
    return json.dumps(data, ensure_ascii=False, indent=1) + "\n"


def binary_pngs(image: ShapeImage, folders: Sequence[str]) -> list[tuple[PurePosixPath, bytes]]:
    """Build the binary PNG of each class of an image: the union of the pixels of its objects.

    Args:
        image: the image.
        folders: the folder name of each class, by class number.

    Returns:
        ``masks/<folder>/<stem>.png`` and its bytes (0 and 255) for each class that has an object, in the
        order of the classes; empty for an image with no object.

    Raises:
        DamagedFile: if the file of a mask cannot be read.
    """
    unions: dict[int, np.ndarray] = {}
    for item in image.shapes:
        mask = shape_mask(item, image.width, image.height)
        unions[item.class_number] = unions[item.class_number] | mask if item.class_number in unions else mask
    return [
        (PurePosixPath(MASKS_FOLDER, folders[number], f"{mask_stem(image)}.png"), _png(unions[number] * ON))
        for number in sorted(unions)
    ]


def _runs(mask: Mask) -> tuple[list[int], tuple[int, int, int, int]]:
    """Cut a mask to the box around its pixels and write that box as the runs of a CVAT ``<mask>``.

    Args:
        mask: ``(height, width)`` booleans.

    Returns:
        The runs (row by row, the first of background) and ``(left, top, width, height)`` of the box in
        pixels; the box is the whole image for a mask with no pixel.
    """
    rows, cols = np.nonzero(mask)
    if not len(rows):
        left, top, width, height = 0, 0, mask.shape[1], mask.shape[0]
    else:
        left, top = int(cols.min()), int(rows.min())
        width, height = int(cols.max()) + 1 - left, int(rows.max()) + 1 - top
    flat = mask[top : top + height, left : left + width].ravel()
    change = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    counts = np.diff(np.concatenate(([0], change, [flat.size]))).tolist()
    if flat[0]:
        counts = [0, *counts]
    return counts, (left, top, width, height)


def cvat_text(images: Sequence[ShapeImage], classes: Sequence[ProjectClass], project: str, stamp: str) -> str:
    """Build ``annotations.xml`` ("CVAT for images 1.1") with polygons and masks.

    Args:
        images: the images of the export, in order.
        classes: the classes of the annotation type (the labels of the task).
        project: the name of the project (the name of the task).
        stamp: the time of the export, ISO 8601 UTC.

    Returns:
        The XML text. Every image is an ``<image>``; a polygon without holes is a ``<polygon>`` and any other
        shape a ``<mask>``, each with ``label``, ``occluded`` 0, ``source`` ``manual`` and ``z_order`` 0, in
        the order of the label.

    Raises:
        DamagedFile: if the file of a mask cannot be read.
    """
    root = cvat_document(images, classes, project, stamp, "polygon")
    for position, image in enumerate(images):
        element = ElementTree.SubElement(
            root,
            "image",
            {"id": str(position), "name": image.name, "width": str(image.width), "height": str(image.height)},
        )
        for item in image.shapes:
            common = {
                "label": classes[item.class_number].name,
                "source": "manual",
                "occluded": "1" if "occluded" in item.flags else "0",
            }
            if item.kind != MASK and not item.holes:
                points = ";".join(
                    f"{number(x * image.width, PIXEL_DIGITS)},{number(y * image.height, PIXEL_DIGITS)}"
                    for x, y in item.points
                )
                polygon = ElementTree.SubElement(
                    element, "polygon", {**common, "points": points, "z_order": "0"}
                )
                cvat_attributes(polygon, item.flags)
                continue
            counts, (left, top, width, height) = _runs(shape_mask(item, image.width, image.height))
            attributes = {
                **common,
                "rle": ", ".join(str(run) for run in counts),
                "left": str(left),
                "top": str(top),
                "width": str(width),
                "height": str(height),
                "z_order": "0",
            }
            ElementTree.SubElement(element, "mask", attributes)
    return cvat_xml(root)
