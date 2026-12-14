"""The LabelMe files of an export: one JSON per image, for boxes and for polygons.

Layout (the images are in ``images/``, written by the export)::

    annotations/<stem>.json    one file per labelled image: ``imagePath`` (``../images/<name>``),
    ``imageData``
                               null, the size and the ``shapes``

A box is a ``rectangle`` of two opposite corners in pixels. A polygon is a ``polygon`` of its points in
pixels;
a polygon with holes is one polygon with each hole joined to the outer ring by a seam, and a mask is traced
into
one polygon per part (as the YOLO-seg export does), so filled with the even-odd rule they cover the same
pixels.
An image nobody labelled has no file; one marked ``complete`` with no shape has a file with an empty list of
``shapes``. Coordinates keep the digits that come back to the same ``1e-6`` of the image. The reader is
``importing/detection/box_labelme.py`` (boxes) and ``importing/segmentation/shape_labelme.py`` (polygons).
"""

import json
from collections.abc import Sequence
from pathlib import PurePosixPath

from continuous_learning.data.formats.boxes import LABELME_FOLDER, PIXEL_DIGITS, BoxImage, pixels
from continuous_learning.data.formats.shapes import ShapeImage, outlines
from continuous_learning.labeling.boxes.boxes import FLAGS
from continuous_learning.projects.project_models import ProjectClass

VERSION = "5.5.0"
IMAGES = "../images"


def labelme_path(image: BoxImage | ShapeImage) -> PurePosixPath:
    """Give where the JSON file of an image goes.

    Args:
        image: the image (of boxes or of shapes).

    Returns:
        ``annotations/<stem>.json`` (the stem of the image file).
    """
    return PurePosixPath(LABELME_FOLDER, f"{PurePosixPath(image.name).stem}.json")


def _shape(
    label: str, kind: str, points: Sequence[tuple[float, float]], on: frozenset[str] = frozenset()
) -> dict[str, object]:
    """Build one entry of ``shapes``.

    Args:
        label: the class name.
        kind: ``rectangle`` or ``polygon``.
        points: the points in pixels.
        on: the flags that are on (written in the ``flags`` of the shape).

    Returns:
        The entry.
    """
    return {
        "label": label,
        "points": [[round(x, PIXEL_DIGITS), round(y, PIXEL_DIGITS)] for x, y in points],
        "group_id": None,
        "description": "",
        "shape_type": kind,
        "flags": {name: True for name in FLAGS if name in on},
    }


def _document(image: BoxImage | ShapeImage, shapes: list[dict[str, object]]) -> str:
    """Write the JSON of an image.

    Args:
        image: the image.
        shapes: its entries.

    Returns:
        The JSON text (UTF-8, indented).
    """
    data: dict[str, object] = {
        "version": VERSION,
        "flags": {},
        "shapes": shapes,
        "imagePath": f"{IMAGES}/{image.name}",
        "imageData": None,
        "imageHeight": image.height,
        "imageWidth": image.width,
    }
    return json.dumps(data, ensure_ascii=False, indent=2) + "\n"


def labelme_boxes_text(image: BoxImage, classes: Sequence[ProjectClass]) -> str | None:
    """Build the JSON file of an image of boxes.

    Args:
        image: the image.
        classes: the classes of the annotation type (a box names its class by position).

    Returns:
        The JSON text with a ``rectangle`` per box; None when the image has no file: nobody labelled it.
    """
    if not image.boxes and not image.complete:
        return None
    shapes = []
    for index, (class_number, (x, y, width, height)) in enumerate(image.boxes):
        left, top = x * image.width, y * image.height
        corners = [(left, top), (left + width * image.width, top + height * image.height)]
        shapes.append(_shape(classes[class_number].name, "rectangle", corners, image.flags_at(index)))
    return _document(image, shapes)


def labelme_shapes_text(image: ShapeImage, classes: Sequence[ProjectClass]) -> str | None:
    """Build the JSON file of an image of polygons and masks.

    Args:
        image: the image.
        classes: the classes of the annotation type.

    Returns:
        The JSON text with a ``polygon`` per polygon (per part for a mask); None when nobody labelled it.

    Raises:
        DamagedFile: if the file of a mask cannot be read.
    """
    if not image.shapes and not image.complete:
        return None
    shapes = []
    for item in image.shapes:
        for ring in outlines(item, image.width, image.height):
            points = [(pixels(x * image.width), pixels(y * image.height)) for x, y in ring]
            shapes.append(_shape(classes[item.class_number].name, "polygon", points, item.flags))
    return _document(image, shapes)
