"""The CVAT XML format ("CVAT for images 1.1"): ``<image name=...>`` with its shapes, read and written.

It holds boxes, and polygons and masks.

**Reading boxes** (``scan_cvat``). A ``<box label=... xtl=... ytl=... xbr=... ybr=...>`` has its corners in
pixels of the image; it is converted with the size the image really has. The image is looked for by its
``name`` next to the XML, under ``images`` there and in the folder of images when the person names one
(``ImageIndex``). The class is the ``label``. A ``<polygon>``, ``<polyline>``, ``<points>``, ``<mask>``,
``<ellipse>``, ``<cuboid>`` or ``<skeleton>`` is refused (``box_shape``); a ``<tag>`` is a label of the whole
image and is ignored; a box with a missing or non-numeric corner is refused (``box_invalid``). The
``occluded="1"`` of a box and its ``<attribute name="truncated">`` or ``difficult`` set to true are flags of
the box. An image listed with no shape is imported with no boxes. The video format (``<track>``) has no
``<image>`` and is refused as unsupported.

**Reading polygons and masks** (``scan_cvat_shapes``). Inside an ``<image>``: ``<polygon label=...
points="x1,y1;x2,y2;...">`` in pixels, and ``<mask label=... rle="n1, n2, ..." left=... top=... width=...
height=...>``, the runs of the mask inside its box, row by row, the first one of background. A ``<box>``,
``<polyline>``, ``<points>``, ``<ellipse>``, ``<cuboid>`` or ``<skeleton>`` is refused (``shape_kind``); a
shape with no label or with values that are not numbers is refused (``shape_invalid``). The shapes are
ordered by ``z_order`` and then by their place in the file.

A file is refused when it declares a DOCTYPE or an entity: the standard library expands entities, so the tree
is built from the events of the expat parser, which reports the declaration before it is used (``parse_xml``,
also used for Pascal VOC).

**Writing** (``cvat_boxes_text`` and ``cvat_shapes_text``): the layout and the rules of an export are told in
``boxes.py`` and ``shapes.py``.
"""

from collections.abc import Sequence
from functools import partial
from pathlib import Path
from xml.etree import ElementTree
from xml.parsers import expat

import numpy as np

from continuous_learning.core.errors_data import BoxFileNotReadable, BoxFileUnsafe, BoxFileUnsupported
from continuous_learning.data.formats.box_scan import (
    CVAT,
    INVALID,
    SHAPE,
    BoxScan,
    ImageBoxes,
    ImageIndex,
    RawBox,
    annotation_roots,
    image_size,
    read_flags,
    relative_box,
)
from continuous_learning.data.formats.boxes import CVAT_ATTRIBUTES, PIXEL_DIGITS, BoxImage, number
from continuous_learning.data.formats.shape_scan import (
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
from continuous_learning.data.formats.shapes import ShapeImage, shape_mask
from continuous_learning.labeling.shapes.geometry import Mask
from continuous_learning.labeling.shapes.shapes import MASK
from continuous_learning.projects.image_records import EXTENSIONS, Candidate
from continuous_learning.projects.project_models import ProjectClass

FILE_MAX = 1024 * 1024 * 1024


SHAPES: frozenset[str] = frozenset({"polygon", "polyline", "points", "mask", "ellipse", "cuboid", "skeleton"})


def cvat_flags(element: ElementTree.Element) -> frozenset[str]:
    """Read the flags of a CVAT shape: its ``occluded`` and the attributes named like a flag.

    Args:
        element: a ``<box>`` or ``<polygon>``.

    Returns:
        The flags that are on.
    """
    marks = {item.attrib.get("name", ""): (item.text or "") for item in element.findall("attribute")}
    return read_flags({"occluded": element.attrib.get("occluded")}, marks)


def _corners(element: ElementTree.Element, size: tuple[int, int], label: str) -> RawBox | str:
    """Turn a ``<box>`` into a box.

    Args:
        element: the element.
        size: the size of the image in pixels.
        label: the class name.

    Returns:
        The box, or ``box_invalid`` when a corner is missing or not a finite number.
    """
    try:
        left, top, right, bottom = (float(element.attrib[key]) for key in ("xtl", "ytl", "xbr", "ybr"))
    except (KeyError, ValueError):
        return INVALID
    if any(value != value or abs(value) == float("inf") for value in (left, top, right, bottom)):
        return INVALID
    return RawBox(label, relative_box(left, top, right - left, bottom - top, size), cvat_flags(element))


def _refuse(path: Path, *_: object) -> None:
    """Refuse a file that declares a DOCTYPE or an entity (the parser calls this when it meets one).

    Args:
        path: the file being read.
        _: what the parser passes (unused).

    Raises:
        BoxFileUnsafe: always.
    """
    raise BoxFileUnsafe(str(path))


def parse_xml(path: Path) -> ElementTree.Element:
    """Read an XML file into a tree, refusing a DOCTYPE and any entity declaration.

    The parser of the standard library expands entities, so a file that declares them (a "billion laughs"
    file) could use all the memory. The tree is built here from the events of the expat parser, which reports
    the declaration before it is used, so the import refuses it. An encoding expat does not know is refused.

    Args:
        path: the file.

    Returns:
        The root element.

    Raises:
        BoxFileUnsafe: if the file declares a DOCTYPE or an entity.
        ExpatError: if the file is not well-formed XML.
        OSError: if the file cannot be read.
    """
    builder = ElementTree.TreeBuilder()
    parser = expat.ParserCreate()
    parser.StartElementHandler = builder.start
    parser.EndElementHandler = builder.end
    parser.CharacterDataHandler = builder.data
    parser.StartDoctypeDeclHandler = partial(_refuse, path)
    parser.EntityDeclHandler = partial(_refuse, path)
    with path.open("rb") as handle:
        parser.ParseFile(handle)
    return builder.close()


def declared_labels(root: ElementTree.Element) -> list[str]:
    """Read the label names the ``<meta>`` declares.

    Args:
        root: the ``<annotations>`` element.

    Returns:
        The names, in order, without repeats.
    """
    found = [(item.text or "").strip() for item in root.findall("./meta//labels/label/name")]
    return [name for name in dict.fromkeys(found) if name]


def scan_cvat(path: Path, images_folder: Path | None = None) -> BoxScan:
    """Read a CVAT XML file: the images it lists that exist, with their boxes.

    Args:
        path: the XML file.
        images_folder: the folder of the images when they are not next to the file, or None.

    Returns:
        The scan; images listed but not found (or not images) are in ``missing`` (the ones whose name matches
        several files, in ``ambiguous``).

    Raises:
        BoxFileNotReadable: if the file is too large or is not XML.
        BoxFileUnsafe: if it declares a DOCTYPE or an entity.
        BoxFileUnsupported: if it is not a CVAT file for images (a video export has ``<track>``).
    """
    try:
        if path.stat().st_size > FILE_MAX:
            raise BoxFileNotReadable(str(path))
        root = parse_xml(path)
    except (OSError, expat.ExpatError) as error:
        raise BoxFileNotReadable(str(path)) from error
    if root.tag != "annotations":
        raise BoxFileUnsupported(str(path))
    if root.find("track") is not None and root.find("image") is None:
        raise BoxFileUnsupported(str(path))
    index = ImageIndex(annotation_roots(path, images_folder))
    by_file: dict[Path, ImageBoxes] = {}
    missing: list[str] = []
    ambiguous: list[str] = []
    for element in root.findall("image"):
        name = element.attrib.get("name", "")
        file = index.find(name) if name else None
        size = image_size(file) if file is not None and file.suffix.lower() in EXTENSIONS else None
        if file is None or size is None:
            (ambiguous if file is None and name and index.is_ambiguous(name) else missing).append(name)
            continue
        entry = by_file.setdefault(file, ImageBoxes(Candidate(file, file.name, str(file.parent))))
        for shape in element:
            if shape.tag in SHAPES:
                entry.refused.append(SHAPE)
            elif shape.tag == "box":
                made = _corners(shape, size, shape.attrib.get("label", "").strip())
                if isinstance(made, str):
                    entry.refused.append(made)
                elif not made.name:
                    entry.refused.append(INVALID)
                else:
                    entry.boxes.append(made)
    ordered = sorted(by_file.values(), key=lambda entry: str(entry.candidate.path))
    return BoxScan(CVAT, ordered, declared_labels(root), missing, ambiguous=ambiguous)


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


CVAT_VERSION = "1.1"


def cvat_document(
    images: Sequence[object], classes: Sequence[ProjectClass], project: str, stamp: str, label_type: str
) -> ElementTree.Element:
    """Build the part of a CVAT file that does not depend on the shapes: version, task and labels.

    Args:
        images: the images of the export (only their number is used).
        classes: the classes of the annotation type (the labels of the task).
        project: the name of the project (the name of the task).
        stamp: the time of the export, ISO 8601 UTC.
        label_type: the type of each label: ``rectangle`` for boxes, ``polygon`` for polygons and masks.

    Returns:
        The ``<annotations>`` element, with ``<version>`` and ``<meta>`` and no ``<image>`` yet.
    """
    root = ElementTree.Element("annotations")
    ElementTree.SubElement(root, "version").text = CVAT_VERSION
    meta = ElementTree.SubElement(root, "meta")
    task = ElementTree.SubElement(meta, "task")
    for tag, text in (
        ("name", project),
        ("size", str(len(images))),
        ("mode", "annotation"),
        ("overlap", "0"),
    ):
        ElementTree.SubElement(task, tag).text = text
    for tag, text in (("created", stamp), ("updated", stamp), ("subset", "default"), ("start_frame", "0")):
        ElementTree.SubElement(task, tag).text = text
    ElementTree.SubElement(task, "stop_frame").text = str(max(0, len(images) - 1))
    labels = ElementTree.SubElement(task, "labels")
    for item in classes:
        label = ElementTree.SubElement(labels, "label")
        ElementTree.SubElement(label, "name").text = item.name
        ElementTree.SubElement(label, "color").text = item.color
        ElementTree.SubElement(label, "type").text = label_type
        declared = ElementTree.SubElement(label, "attributes")
        for name in CVAT_ATTRIBUTES:  # the flags CVAT keeps as attributes, so it reads them back
            attribute = ElementTree.SubElement(declared, "attribute")
            for tag, text in (
                ("name", name),
                ("mutable", "False"),
                ("input_type", "checkbox"),
                ("default_value", "false"),
                ("values", "false"),
            ):
                ElementTree.SubElement(attribute, tag).text = text
    ElementTree.SubElement(meta, "dumped").text = stamp
    return root


def cvat_attributes(shape: ElementTree.Element, on: frozenset[str]) -> None:
    """Write the flags of a CVAT shape that CVAT keeps as attributes (``occluded`` is on the shape itself).

    Args:
        shape: the ``<box>`` or ``<polygon>``.
        on: the flags that are on.
    """
    for name in CVAT_ATTRIBUTES:
        if name in on:
            ElementTree.SubElement(shape, "attribute", {"name": name}).text = "true"


def cvat_xml(root: ElementTree.Element) -> str:
    """Write a CVAT document as text.

    Args:
        root: the ``<annotations>`` element.

    Returns:
        The XML text (UTF-8 declaration, indented).
    """
    ElementTree.indent(root)
    return '<?xml version="1.0" encoding="utf-8"?>\n' + ElementTree.tostring(root, encoding="unicode") + "\n"


def cvat_boxes_text(
    images: Sequence[BoxImage], classes: Sequence[ProjectClass], project: str, stamp: str
) -> str:
    """Build ``annotations.xml`` ("CVAT for images 1.1").

    Args:
        images: the images of the export, in order.
        classes: the classes of the annotation type (the labels of the task).
        project: the name of the project (the name of the task).
        stamp: the time of the export, ISO 8601 UTC.

    Returns:
        The XML text (UTF-8 declaration, indented). Every labeled image is an ``<image>`` (one still to
        label is left out, so an import does not read it as one without objects); its boxes are ``<box>``
        with ``label``, the corners in pixels, ``occluded`` (1 when flagged), ``source`` ``manual`` and an
        ``<attribute>`` for each of ``truncated`` and ``difficult`` that is on.
    """
    images = [image for image in images if image.labeled or image.boxes]
    root = cvat_document(images, classes, project, stamp, "rectangle")
    for position, image in enumerate(images):
        element = ElementTree.SubElement(
            root,
            "image",
            {"id": str(position), "name": image.name, "width": str(image.width), "height": str(image.height)},
        )
        for index, (class_number, (x, y, width, height)) in enumerate(image.boxes):
            left, top = x * image.width, y * image.height
            on = image.flags_at(index)
            box = ElementTree.SubElement(
                element,
                "box",
                {
                    "label": classes[class_number].name,
                    "source": "manual",
                    "occluded": "1" if "occluded" in on else "0",
                    "xtl": number(left, PIXEL_DIGITS),
                    "ytl": number(top, PIXEL_DIGITS),
                    "xbr": number(left + width * image.width, PIXEL_DIGITS),
                    "ybr": number(top + height * image.height, PIXEL_DIGITS),
                    "z_order": "0",
                },
            )
            cvat_attributes(box, on)
    return cvat_xml(root)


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


def cvat_shapes_text(
    images: Sequence[ShapeImage], classes: Sequence[ProjectClass], project: str, stamp: str
) -> str:
    """Build ``annotations.xml`` ("CVAT for images 1.1") with polygons and masks.

    Args:
        images: the images of the export, in order.
        classes: the classes of the annotation type (the labels of the task).
        project: the name of the project (the name of the task).
        stamp: the time of the export, ISO 8601 UTC.

    Returns:
        The XML text. Every labeled image is an ``<image>`` (one still to label is left out, so an import
        does not read it as one without objects); a polygon without holes is a ``<polygon>`` and any other
        shape a ``<mask>``, each with ``label``, ``occluded`` 0, ``source`` ``manual`` and ``z_order`` 0, in
        the order of the label.

    Raises:
        DamagedFile: if the file of a mask cannot be read.
    """
    images = [image for image in images if image.labeled or image.shapes]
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
