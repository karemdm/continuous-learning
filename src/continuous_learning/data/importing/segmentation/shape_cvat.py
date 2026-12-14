"""Reading polygons and masks from a CVAT XML file ("CVAT for images 1.1").

The file is parsed and its images found as for boxes (``box_cvat.py``: a DOCTYPE or an entity is refused, a
video export is unsupported). Inside an ``<image>``:

- ``<polygon label=... points="x1,y1;x2,y2;...">`` in pixels of the image;
- ``<mask label=... rle="n1, n2, ..." left=... top=... width=... height=...>``: the runs of the mask inside
  its box, row by row, the first one of background.

A ``<box>``, ``<polyline>``, ``<points>``, ``<ellipse>``, ``<cuboid>`` or ``<skeleton>`` is not a region and
is refused (``shape_kind``); a ``<tag>`` labels the whole image and is ignored; a shape with no label or with
values that are not numbers is refused (``shape_invalid``). The shapes are ordered by ``z_order`` and then by
their place in the file, the order of the objects of each image.
"""

from pathlib import Path
from xml.etree import ElementTree
from xml.parsers import expat

from continuous_learning.core.errors_data import BoxFileNotReadable, BoxFileUnsupported
from continuous_learning.data.importing.detection.box_cvat import (
    FILE_MAX,
    cvat_flags,
    declared_labels,
    parse_xml,
)
from continuous_learning.data.importing.detection.box_scan import CVAT, ImageIndex, annotation_roots
from continuous_learning.data.importing.segmentation.shape_scan import (
    CVAT_MASK,
    RINGS,
    SHAPE_INVALID,
    SHAPE_KIND,
    CvatRuns,
    Located,
    RawShape,
    Rings,
    ShapeScan,
    relative_ring,
)

OTHER_SHAPES: frozenset[str] = frozenset({"box", "polyline", "points", "ellipse", "cuboid", "skeleton"})


def _z_order(element: ElementTree.Element) -> float:
    """Read the ``z_order`` of a shape.

    Args:
        element: the shape.

    Returns:
        The number, 0 when it is missing or not a whole number.
    """
    try:
        return float(int(element.attrib.get("z_order", "0")))
    except ValueError:
        return 0.0


def _polygon(element: ElementTree.Element, size: tuple[int, int]) -> Rings | None:
    """Read the points of a ``<polygon>``.

    Args:
        element: the element.
        size: ``(width, height)`` of the image in pixels.

    Returns:
        The rings (one) relative to the image, or None when the points are not pairs of numbers.
    """
    numbers: list[object] = []
    for pair in element.attrib.get("points", "").split(";"):
        try:
            x, y = (float(value) for value in pair.split(","))
        except ValueError:
            return None
        numbers.extend((x, y))
    ring = relative_ring(numbers, size)
    return None if ring is None else (ring,)


def _mask(element: ElementTree.Element) -> CvatRuns | None:
    """Read the runs and the box of a ``<mask>``.

    Args:
        element: the element.

    Returns:
        ``(counts, left, top, width, height)``, or None when a value is missing or not a whole number, or a
        run is negative.
    """
    try:
        counts = tuple(int(float(value)) for value in element.attrib["rle"].split(",") if value.strip())
        box = (int(float(element.attrib[key])) for key in ("left", "top", "width", "height"))
        left, top, width, height = box
    except (KeyError, ValueError, OverflowError):
        return None
    if any(value < 0 for value in counts):
        return None
    return counts, left, top, width, height


def cvat_shape(element: ElementTree.Element, size: tuple[int, int], position: int) -> RawShape | str | None:
    """Turn one child of an ``<image>`` into a shape, or say why it is not one.

    Args:
        element: the child.
        size: ``(width, height)`` of the image in pixels.
        position: its place among the shapes of the file.

    Returns:
        The shape, the reason it was refused (``shape_kind`` or ``shape_invalid``), or None for a child that
        is not a shape (a ``<tag>``).
    """
    if element.tag in OTHER_SHAPES:
        return SHAPE_KIND
    if element.tag not in ("polygon", "mask"):
        return None
    label = element.attrib.get("label", "").strip()
    data: Rings | CvatRuns | None = _polygon(element, size) if element.tag == "polygon" else _mask(element)
    if not label or data is None:
        return SHAPE_INVALID
    kind = RINGS if element.tag == "polygon" else CVAT_MASK
    return RawShape(label, kind, data, (_z_order(element), float(position)), flags=cvat_flags(element))


def scan_cvat_shapes(path: Path, images_folder: Path | None = None) -> ShapeScan:
    """Read a CVAT XML file: the images it lists that exist, with their polygons and masks.

    Args:
        path: the XML file.
        images_folder: the folder of the images when they are not next to the file, or None.

    Returns:
        The scan; the shapes of each image ordered by z-order, then by their place in the file.

    Raises:
        BoxFileNotReadable: if the file is too large or is not XML.
        BoxFileUnsafe: if it declares a DOCTYPE or an entity.
        BoxFileUnsupported: if it is not a CVAT file for images.
    """
    try:
        if path.stat().st_size > FILE_MAX:
            raise BoxFileNotReadable(str(path))
        root = parse_xml(path)
    except (OSError, expat.ExpatError) as error:
        raise BoxFileNotReadable(str(path)) from error
    if root.tag != "annotations" or (root.find("track") is not None and root.find("image") is None):
        raise BoxFileUnsupported(str(path))
    located = Located(ImageIndex(annotation_roots(path, images_folder)))
    position = 0
    for element in root.findall("image"):
        entry = located.find(element.attrib.get("name", ""))
        if entry is None:
            continue
        for child in element:
            made = cvat_shape(child, entry.size, position)
            position += 1
            if isinstance(made, str):
                entry.refused.append(made)
            elif made is not None:
                entry.shapes.append(made)
    images = located.ordered()
    for entry in images:
        entry.shapes.sort(key=lambda shape: shape.order)
    return ShapeScan(CVAT, images, declared_labels(root), located.missing, ambiguous=located.ambiguous)
