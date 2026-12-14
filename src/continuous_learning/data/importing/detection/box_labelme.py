"""Reading boxes from LabelMe JSON: one file per image, the ``rectangle`` shapes are the boxes.

The files, the images and the shapes are read by ``labelme_read.py``. A ``rectangle`` is two opposite corners
in
pixels of the image (any two; the box is the one they span); the class is its ``label``. A ``polygon``, a
``circle``, a ``line``, a ``linestrip``, a ``point``, a ``mask`` or any other shape is not a box and is
refused
(``box_shape``); a rectangle with no label or with points that are not two pairs of numbers is
``box_invalid``.
An image whose file has no shape is imported with no box. The ``flags`` object of a shape (``occluded``,
``truncated`` and ``difficult`` set to true) gives the flags of the box; ``group_id`` is not read.
"""

from pathlib import Path

from continuous_learning.data.importing.detection.box_scan import (
    INVALID,
    LABELME,
    SHAPE,
    BoxScan,
    ImageBoxes,
    RawBox,
    relative_box,
)
from continuous_learning.data.importing.detection.labelme_read import (
    RECTANGLE,
    LabelmeShape,
    read_labelme,
)

CORNERS = 2


def labelme_box(shape: LabelmeShape, size: tuple[int, int]) -> RawBox | str:
    """Turn a shape into a box, or say why it is not one.

    Args:
        shape: the shape.
        size: the size of the image in pixels.

    Returns:
        The box, ``box_shape`` for a shape that is not a rectangle, or ``box_invalid``.
    """
    if shape.kind != RECTANGLE:
        return SHAPE
    if not shape.label or shape.points is None or len(shape.points) != CORNERS:
        return INVALID
    (x1, y1), (x2, y2) = shape.points
    left, top = min(x1, x2), min(y1, y2)
    return RawBox(shape.label, relative_box(left, top, abs(x2 - x1), abs(y2 - y1), size), shape.flags)


def scan_labelme(path: Path, images_folder: Path | None = None) -> BoxScan:
    """Read LabelMe files: the images they describe that exist, with their boxes.

    Args:
        path: a folder of JSON files (searched in all its subfolders) or one file.
        images_folder: the folder of the images when they are not beside the files, or None.

    Returns:
        The scan; a file whose image is not found is in ``missing``, one that matches several files in
        ``ambiguous``, one that cannot be read in ``unreadable``.

    Raises:
        BoxFileNotReadable: if the source is one file that cannot be read.
    """
    source = read_labelme(path, images_folder)
    items = []
    for image in source.images:
        entry = ImageBoxes(image.candidate)
        for shape in image.shapes:
            made = labelme_box(shape, image.size)
            if isinstance(made, str):
                entry.refused.append(made)
            else:
                entry.boxes.append(made)
        items.append(entry)
    return BoxScan(
        LABELME, items, [], source.missing, ambiguous=source.ambiguous, unreadable=source.unreadable
    )
