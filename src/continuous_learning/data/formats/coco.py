"""The COCO format: one JSON with ``images``, ``annotations`` and ``categories``, read and written.

It holds boxes, and polygons and masks.

**Reading boxes** (``scan_coco``). ``images[].file_name`` is looked for next to the JSON, under ``images``
there and, when the person names one, in the folder of images (``ImageIndex``). Each annotation's ``bbox`` is
``[x, y, width, height]`` in pixels of the image (top left origin); it is converted with the size the image
really has. The class of an annotation is the name of its ``category_id`` in ``categories``; when the file has
categories and the id is not one of them the annotation is refused (``box_category_unknown``), and a file with
no categories at all names a class by its id. An annotation of an image the file does not list is counted
(``unlisted_boxes``). An annotation with ``iscrowd`` set is read as a box flagged ``difficult``; ``occluded``,
``truncated`` and ``difficult`` (also inside ``attributes``) are the other flags. One with no ``bbox`` (a
segmentation only) is refused (``box_shape``) and one whose ``bbox`` is not four numbers is refused
(``box_invalid``). An image the file lists with no annotation is imported with no boxes. An image listed with
``"complete": false`` (what an export of this app writes for an image in progress) is never marked complete.

**Reading polygons and masks** (``scan_coco_shapes``). The images are found as for boxes. The
``segmentation`` of an annotation is a list of polygons, each a flat list ``x1, y1, x2, y2, ...`` in pixels
(a polygon with fewer than 3 points or a value that is not a number refuses the object, ``shape_invalid``),
or a run-length ``{"size": [height, width], "counts": ...}``, ``counts`` a list of runs or the compressed
string of the COCO API. ``iscrowd`` marks a region of many objects (``RawShape.crowd``), which the import
refuses. An annotation with no ``segmentation`` is refused (``shape_kind``). Unlike a box, a shape whose
``category_id`` is not in ``categories`` is kept, its class named by the id. The annotations are ordered by
their ``id`` (then by place in the file), the order of the objects of each image. ``"complete": false`` is
read as for boxes.

**Writing** (``coco_boxes_text`` and ``coco_shapes_text``): the layout and the rules of an export are told in
``boxes.py`` and ``shapes.py``.
"""

import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from continuous_learning.core.errors_data import BoxFileNotReadable
from continuous_learning.data.formats.box_scan import (
    DATASET_FILE_MAX,
    INVALID,
    SHAPE,
    UNKNOWN_CATEGORY,
    BoxScan,
    ImageBoxes,
    ImageIndex,
    RawBox,
    annotation_roots,
    image_size,
    read_flags,
    relative_box,
)
from continuous_learning.data.formats.boxes import COCO, BoxImage, pixels
from continuous_learning.data.formats.shape_scan import (
    COCO_RLE,
    RINGS,
    SHAPE_INVALID,
    SHAPE_KIND,
    Located,
    RawShape,
    ShapeScan,
    relative_ring,
)
from continuous_learning.data.formats.shapes import ShapeImage, ShapeItem, shape_mask
from continuous_learning.labeling.boxes.boxes import FLAGS
from continuous_learning.labeling.shapes.crossing import crossings
from continuous_learning.labeling.shapes.geometry import Ring, rasterize, ring_area
from continuous_learning.labeling.shapes.mask_pixels import rle_encode
from continuous_learning.labeling.shapes.shapes import MASK
from continuous_learning.projects.image_records import EXTENSIONS, Candidate
from continuous_learning.projects.project_models import ProjectClass


def finite_number(value: Any) -> float | None:
    """Read a finite number.

    Args:
        value: any JSON value.

    Returns:
        The number as a float, or None when it is not a finite number (a boolean is not one).
    """
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        return None
    return float(value)


def load_coco(path: Path) -> dict[str, Any]:
    """Read the JSON of a COCO file.

    Args:
        path: the file.

    Returns:
        The top-level object.

    Raises:
        BoxFileNotReadable: if the file is too large, is not UTF-8 JSON or is not a COCO file (an object with
            a list of ``images`` and a list of ``annotations``).
    """
    try:
        if path.stat().st_size > DATASET_FILE_MAX:
            raise BoxFileNotReadable(str(path))
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as error:  # a UnicodeDecodeError is a ValueError
        raise BoxFileNotReadable(str(path)) from error
    if not isinstance(data, dict) or not isinstance(data.get("images"), list):
        raise BoxFileNotReadable(str(path))
    if not isinstance(data.get("annotations", []), list):
        raise BoxFileNotReadable(str(path))
    return data


def coco_categories(data: dict[str, Any]) -> dict[Any, str]:
    """Map the ``category_id`` of the file to its name.

    Args:
        data: the COCO object.

    Returns:
        The names by id (a category with no name is named by its id).
    """
    names: dict[Any, str] = {}
    for item in data.get("categories", []):
        if isinstance(item, dict) and isinstance(item.get("id"), int | str):
            names[item["id"]] = str(item.get("name", item["id"])).strip() or str(item["id"])
    return names


def _box(annotation: dict[str, Any], name: str, size: tuple[int, int]) -> RawBox | str:
    """Turn one annotation into a box, or say why it is not one.

    Args:
        annotation: the COCO annotation.
        name: the class name of its category.
        size: the size of the image in pixels.

    Returns:
        The box, or the reason it was refused (``box_shape`` or ``box_invalid``).
    """
    raw = annotation.get("bbox")
    if raw is None:
        return SHAPE
    if not isinstance(raw, list) or len(raw) != 4:
        return INVALID
    values = [finite_number(item) for item in raw]
    if any(item is None for item in values):
        return INVALID
    x, y, width, height = (float(item) for item in values if item is not None)
    attributes = annotation.get("attributes")
    flags = read_flags(annotation, attributes if isinstance(attributes, dict) else None)
    if annotation.get("iscrowd") in (1, True):
        flags |= {"difficult"}
    return RawBox(name, relative_box(x, y, width, height, size), flags)


def scan_coco(path: Path, images_folder: Path | None = None) -> BoxScan:
    """Read a COCO file: the images it lists that exist, with their boxes.

    Args:
        path: the JSON file.
        images_folder: the folder of the images when they are not next to the file, or None.

    Returns:
        The scan; images listed but not found (or not images) are in ``missing`` (the ones whose name matches
        several files, in ``ambiguous``), an annotation of an image the file does not list is counted in
        ``unlisted_boxes`` and an image in the folders searched that the file does not list, in ``unlisted``.

    Raises:
        BoxFileNotReadable: if the file is not a COCO file.
    """
    data = load_coco(path)
    names = coco_categories(data)
    index = ImageIndex(annotation_roots(path, images_folder))
    found: dict[Any, ImageBoxes] = {}
    sizes: dict[Any, tuple[int, int]] = {}
    missing: list[str] = []
    ambiguous: list[str] = []
    by_file: dict[Path, ImageBoxes] = {}
    listed: set[Any] = set()  # the ids of every image the file lists, found or not
    unlisted_boxes = 0
    for item in data["images"]:
        if not isinstance(item, dict) or not isinstance(item.get("id"), int | str):
            continue
        if not isinstance(item.get("file_name"), str):
            continue
        listed.add(item["id"])
        file = index.find(item["file_name"])
        size = image_size(file) if file is not None and file.suffix.lower() in EXTENSIONS else None
        if file is None or size is None:
            (ambiguous if file is None and index.is_ambiguous(item["file_name"]) else missing).append(
                item["file_name"]
            )
            continue
        entry = by_file.setdefault(file, ImageBoxes(Candidate(file, file.name, str(file.parent))))
        entry.in_progress = entry.in_progress or item.get("complete") is False
        found[item["id"]] = entry
        sizes[item["id"]] = size
    for annotation in data.get("annotations", []):
        if not isinstance(annotation, dict):
            continue
        key, category = annotation.get("image_id"), annotation.get("category_id")
        if not isinstance(key, int | str) or key not in found:
            unlisted_boxes += 0 if isinstance(key, int | str) and key in listed else 1
            continue
        if names and (not isinstance(category, int | str) or category not in names):
            found[key].refused.append(UNKNOWN_CATEGORY)
            continue
        name = names.get(category, str(category)) if isinstance(category, int | str) else str(category)
        made = _box(annotation, name, sizes[key])
        if isinstance(made, str):
            found[key].refused.append(made)
        else:
            found[key].boxes.append(made)
    ordered = sorted(by_file.values(), key=lambda entry: str(entry.candidate.path))
    return BoxScan(
        COCO,
        ordered,
        list(names.values()),
        missing,
        index.count_unused(by_file),
        ambiguous=ambiguous,
        unlisted_boxes=unlisted_boxes,
    )


def _order(annotation: dict[str, Any], position: int) -> tuple[float, ...]:
    """Give the place of an annotation: its numeric id, then its place in the file.

    Args:
        annotation: the COCO annotation.
        position: its place in ``annotations``.

    Returns:
        ``(id, position)``; an id that is not a number counts as the position.
    """
    found = finite_number(annotation.get("id"))
    return (found if found is not None else float(position), float(position))


def coco_shape(annotation: dict[str, Any], name: str, size: tuple[int, int], position: int) -> RawShape | str:
    """Turn one annotation into a shape, or say why it is not one.

    Args:
        annotation: the COCO annotation.
        name: the class name of its category.
        size: ``(width, height)`` of the image in pixels.
        position: the place of the annotation in the file.

    Returns:
        The shape, or the reason it was refused (``shape_kind`` or ``shape_invalid``).
    """
    raw = annotation.get("segmentation")
    crowd = annotation.get("iscrowd") in (1, True)
    order = _order(annotation, position)
    if raw is None or raw == []:
        return SHAPE_KIND
    if isinstance(raw, dict):
        if not isinstance(raw.get("counts"), list | str) or not isinstance(raw.get("size"), list):
            return SHAPE_INVALID
        return RawShape(name, COCO_RLE, raw, order, crowd)
    if not isinstance(raw, list):
        return SHAPE_INVALID
    rings = []
    for part in raw:
        ring = relative_ring(part, size) if isinstance(part, list) else None
        if ring is None:
            return SHAPE_INVALID
        rings.append(ring)
    attributes = annotation.get("attributes")
    flags = read_flags(annotation, attributes if isinstance(attributes, dict) else None)
    return RawShape(name, RINGS, tuple(rings), order, crowd, flags)


def scan_coco_shapes(path: Path, images_folder: Path | None = None) -> ShapeScan:
    """Read a COCO file: the images it lists that exist, with their polygons and masks.

    Args:
        path: the JSON file.
        images_folder: the folder of the images when they are not next to the file, or None.

    Returns:
        The scan; the shapes of each image in the order of their annotation id, and the images in the folders
        searched that the file does not list counted in ``unlisted``.

    Raises:
        BoxFileNotReadable: if the file is not a COCO file.
    """
    data = load_coco(path)
    names = coco_categories(data)
    index = ImageIndex(annotation_roots(path, images_folder))
    located = Located(index)
    found = {}
    for item in data["images"]:
        if not isinstance(item, dict) or not isinstance(item.get("id"), int | str):
            continue
        if not isinstance(item.get("file_name"), str):
            continue
        entry = located.find(item["file_name"])
        if entry is not None:
            entry.in_progress = entry.in_progress or item.get("complete") is False
            found[item["id"]] = entry
    for position, annotation in enumerate(data.get("annotations", [])):
        if not isinstance(annotation, dict):
            continue
        key, category = annotation.get("image_id"), annotation.get("category_id")
        if not isinstance(key, int | str) or key not in found:
            continue
        entry = found[key]
        name = names.get(category, str(category)) if isinstance(category, int | str) else str(category)
        made = coco_shape(annotation, name, entry.size, position)
        if isinstance(made, str):
            entry.refused.append(made)
        else:
            entry.shapes.append(made)
    images = located.ordered()
    for entry in images:
        entry.shapes.sort(key=lambda shape: shape.order)
    return ShapeScan(
        COCO,
        images,
        list(names.values()),
        located.missing,
        index.count_unused(located.by_file),
        ambiguous=located.ambiguous,
    )


def image_entry(position: int, image: BoxImage | ShapeImage) -> dict[str, object]:
    """Write one image of ``images`` in ``annotations.json``.

    Args:
        position: its id in the file (from 1).
        image: the image.

    Returns:
        ``id``, ``file_name``, ``width`` and ``height``, and ``"complete": false`` for an image in progress,
        so an import of the file keeps it in progress (other tools ignore the key).
    """
    entry: dict[str, object] = {
        "id": position,
        "file_name": image.name,
        "width": image.width,
        "height": image.height,
    }
    if not image.complete:
        entry["complete"] = False
    return entry


def coco_boxes_text(images: Sequence[BoxImage], classes: Sequence[ProjectClass], project: str) -> str:
    """Build ``annotations.json`` (COCO).

    Args:
        images: the images of the export, in order.
        classes: the classes of the annotation type; ``category_id`` is the position plus one.
        project: the name of the project (for the ``info`` block).

    Returns:
        The JSON text (UTF-8, indented). Every labeled image is listed (one still to label is left out, so
        an import does not read it as one without objects), one in progress with ``"complete": false``; an
        annotation is ``iscrowd: 0`` with its ``area`` and, for a box with flags, ``attributes``
        (``{"occluded": true, ...}``).
    """
    listed: list[dict[str, object]] = []
    annotations: list[dict[str, object]] = []
    for position, image in enumerate((image for image in images if image.labeled or image.boxes), 1):
        listed.append(image_entry(position, image))
        for index, (class_number, (x, y, width, height)) in enumerate(image.boxes):
            box = [
                pixels(x * image.width),
                pixels(y * image.height),
                pixels(width * image.width),
                pixels(height * image.height),
            ]
            annotation: dict[str, object] = {
                "id": len(annotations) + 1,
                "image_id": position,
                "category_id": class_number + 1,
                "bbox": box,
                "area": pixels(box[2] * box[3]),
                "iscrowd": 0,
            }
            on = image.flags_at(index)
            if on:
                annotation["attributes"] = {name: True for name in FLAGS if name in on}
            annotations.append(annotation)
    data = {
        "info": {"description": project},
        "images": listed,
        "annotations": annotations,
        "categories": [{"id": index + 1, "name": item.name} for index, item in enumerate(classes)],
    }
    return json.dumps(data, ensure_ascii=False, indent=1) + "\n"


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


def coco_shapes_text(images: Sequence[ShapeImage], classes: Sequence[ProjectClass], project: str) -> str:
    """Build ``annotations.json`` (COCO).

    Args:
        images: the images of the export, in order.
        classes: the classes of the annotation type; ``category_id`` is the position plus one.
        project: the name of the project (for the ``info`` block).

    Returns:
        The JSON text (UTF-8, indented). Every labeled image is listed (one still to label is left out, so
        an import does not read it as one without objects), one in progress with ``"complete": false``; an
        annotation is ``iscrowd: 0``, with ``attributes`` for a polygon that has flags.

    Raises:
        DamagedFile: if the file of a mask cannot be read.
    """
    listed: list[dict[str, object]] = []
    annotations: list[dict[str, object]] = []
    for position, image in enumerate((image for image in images if image.labeled or image.shapes), 1):
        listed.append(image_entry(position, image))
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
        "categories": [{"id": index + 1, "name": item.name} for index, item in enumerate(classes)],
    }
    return json.dumps(data, ensure_ascii=False, indent=1) + "\n"
