"""Reading polygons and masks from a COCO file: ``images``, ``annotations`` and ``categories`` in one JSON.

The images are found as for boxes (``box_coco.py``). The ``segmentation`` of an annotation is one of:

- a list of polygons, each a flat list ``x1, y1, x2, y2, ...`` in pixels of the image: the parts of one
  object (a polygon with fewer than 3 points or a value that is not a number refuses the object,
  ``shape_invalid``);
- a run-length ``{"size": [height, width], "counts": ...}``, ``counts`` a list of runs (uncompressed) or the
  compressed string of the COCO API; it is checked against the size of the image when it is used.

``iscrowd`` marks a region of many objects (``RawShape.crowd``), which the import refuses. An annotation
with no ``segmentation`` (a box only) is refused (``shape_kind``). The annotations are ordered by their ``id``
(then by place in the file), the order of the objects of each image.
"""

from pathlib import Path
from typing import Any

from continuous_learning.data.importing.detection.box_coco import coco_categories, finite_number, load_coco
from continuous_learning.data.importing.detection.box_scan import (
    COCO,
    ImageIndex,
    annotation_roots,
    read_flags,
)
from continuous_learning.data.importing.segmentation.shape_scan import (
    COCO_RLE,
    RINGS,
    SHAPE_INVALID,
    SHAPE_KIND,
    Located,
    RawShape,
    ShapeScan,
    relative_ring,
)


def _order(annotation: dict[str, Any], position: int) -> tuple[float, ...]:
    """Give the place of an annotation: its numeric id, then its place in the file.

    Args:
        annotation: the COCO annotation.
        position: its place in ``annotations``.

    Returns:
        ``(id, position)``; an id that is not a number counts as the position.
    """
    number = finite_number(annotation.get("id"))
    return (number if number is not None else float(position), float(position))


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
        The scan; the shapes of each image in the order of their annotation id.

    Raises:
        BoxFileNotReadable: if the file is not a COCO file.
    """
    data = load_coco(path)
    names = coco_categories(data)
    located = Located(ImageIndex(annotation_roots(path, images_folder)))
    found = {}
    for item in data["images"]:
        if not isinstance(item, dict) or not isinstance(item.get("id"), int | str):
            continue
        if not isinstance(item.get("file_name"), str):
            continue
        entry = located.find(item["file_name"])
        if entry is not None:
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
    return ShapeScan(COCO, images, list(names.values()), located.missing, ambiguous=located.ambiguous)
