"""Reading polygons from LabelMe JSON: one file per image, the ``polygon`` shapes are the regions.

The files, the images and the shapes are read by ``detection/labelme_read.py``. A ``polygon`` has its points
in
pixels of the image; the class is its ``label``. A ``rectangle``, a ``circle``, a ``line``, a ``linestrip``, a
``point``, a ``mask`` or any other shape is not a polygon and is refused (``shape_kind``); a polygon with no
label or with fewer than three points, or points that are not pairs of numbers, is ``shape_invalid``. The
shapes keep the order of the file, the order of the objects of the image.
"""

from pathlib import Path

from continuous_learning.data.importing.detection.box_scan import LABELME
from continuous_learning.data.importing.detection.labelme_read import POLYGON, LabelmeShape, read_labelme
from continuous_learning.data.importing.segmentation.shape_scan import (
    RINGS,
    SHAPE_INVALID,
    SHAPE_KIND,
    ImageShapes,
    RawShape,
    ShapeScan,
    relative_ring,
)


def labelme_polygon(shape: LabelmeShape, size: tuple[int, int], position: int) -> RawShape | str:
    """Turn a shape into a polygon, or say why it is not one.

    Args:
        shape: the shape.
        size: the size of the image in pixels.
        position: its place among the shapes of the image.

    Returns:
        The shape, ``shape_kind`` for a shape that is not a polygon, or ``shape_invalid``.
    """
    if shape.kind != POLYGON:
        return SHAPE_KIND
    flat: list[object] = [value for point in shape.points or () for value in point]
    ring = relative_ring(flat, size) if shape.points is not None else None
    if not shape.label or ring is None:
        return SHAPE_INVALID
    return RawShape(shape.label, RINGS, (ring,), (float(position),), flags=shape.flags)


def scan_labelme_shapes(path: Path, images_folder: Path | None = None) -> ShapeScan:
    """Read LabelMe files: the images they describe that exist, with their polygons.

    Args:
        path: a folder of JSON files (searched in all its subfolders) or one file.
        images_folder: the folder of the images when they are not beside the files, or None.

    Returns:
        The scan; a file whose image is not found is in ``missing``, one that matches several files in
        ``ambiguous``.

    Raises:
        BoxFileNotReadable: if the source is one file that cannot be read.
    """
    source = read_labelme(path, images_folder)
    items = []
    for image in source.images:
        entry = ImageShapes(image.candidate, image.size)
        for position, shape in enumerate(image.shapes):
            made = labelme_polygon(shape, image.size, position)
            if isinstance(made, str):
                entry.refused.append(made)
            else:
                entry.shapes.append(made)
        items.append(entry)
    return ShapeScan(
        LABELME, items, [], source.missing, ambiguous=source.ambiguous, unreadable=source.unreadable
    )
