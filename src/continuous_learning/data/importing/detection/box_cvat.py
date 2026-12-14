"""Reading boxes from a CVAT XML file ("CVAT for images 1.1"): ``<image name=...>`` with ``<box>`` children.

A ``<box label=... xtl=... ytl=... xbr=... ybr=...>`` has its corners in pixels of the image; it is converted
with the size the image really has. The image is looked for by its ``name`` next to the XML, under ``images``
there and in the folder of images when the person names one (``ImageIndex``). The class is the ``label``.

A ``<polygon>``, ``<polyline>``, ``<points>``, ``<mask>``, ``<ellipse>``, ``<cuboid>`` or ``<skeleton>`` is
refused (``box_shape``); a ``<tag>`` is a label of the whole image and is ignored; a box with a missing or
non-numeric corner is refused (``box_invalid``). The ``occluded="1"`` of a box and its
``<attribute name="truncated">`` or ``difficult`` set to true are flags of the box. An image listed with no
shape is imported with no boxes.
The video format (``<track>``) has no ``<image>`` and is refused as unsupported.

A file is refused when it declares a DOCTYPE or an entity: the standard library expands entities, so the
tree is built from the events of the expat parser, which reports the declaration before it is used.
"""

from functools import partial
from pathlib import Path
from xml.etree import ElementTree
from xml.parsers import expat

from continuous_learning.core.errors_data import BoxFileNotReadable, BoxFileUnsafe, BoxFileUnsupported
from continuous_learning.data.importing.detection.box_scan import (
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
from continuous_learning.data.media.image_records import EXTENSIONS, Candidate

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
