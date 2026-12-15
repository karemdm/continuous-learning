"""The Pascal VOC format: one XML per image with ``<object>`` children, read and written for boxes.

**Reading** (``scan_voc``). The source is a folder (every ``.xml`` under it is read, in order) or one file. A
file is ``<annotation><filename>a.jpg</filename><object><name>cat</name><bndbox><xmin/><ymin/><xmax/><ymax/>
</bndbox></object></annotation>``; the corners are in pixels of the image, converted with the size the image
really has (the ``<size>`` the file states is never used). The class is the ``<name>``. The image is the
``<filename>`` looked for next to the XML, under the same folders as the XML (the folder mirrored under
``images`` or ``JPEGImages`` beside it) and in the folder of images when the person names one
(``ImageIndex``); when that finds no image, the one with the stem of the XML. Two XML files that name the same
image have their objects joined. An ``<object>`` with no ``<bndbox>`` but a ``<polygon>`` or a
``<segmentation>`` is refused as ``box_shape``; one with a missing or non-numeric corner, or no name, as
``box_invalid``. A ``<difficult>``, ``<truncated>`` or ``<occluded>`` set to 1 is a flag of the box. The XML
is read by ``cvat.parse_xml``, which refuses a DOCTYPE and any entity; such a file is refused for the whole
source. A file that is too large, is not XML or is not a VOC annotation is named in ``BoxScan.unreadable``
and skipped; a source that is one such file is refused.

**Writing** (``voc_path`` and ``voc_text``). ``annotations/<stem>.xml``, one file per labelled image:
``<annotation>`` with the file name, the size and one ``<object>`` per box (``name`` and ``bndbox`` in
pixels). An image nobody labelled has no XML file; one marked complete with no box has a file with no
``<object>``. The corners keep the digits that come back to the same ``1e-6`` of the image, with no offset.
``truncated`` and ``difficult`` are 1 for a box with that flag and 0 otherwise, ``occluded`` is written (as 1)
only for an occluded box, and the depth is written as 3.
"""

import os
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path, PurePosixPath
from xml.etree import ElementTree
from xml.parsers import expat

from continuous_learning.core.errors_data import BoxFileNotReadable
from continuous_learning.data.formats.box_scan import (
    INVALID,
    SHAPE,
    VOC,
    BoxScan,
    ImageBoxes,
    ImageIndex,
    RawBox,
    image_size,
    read_flags,
    relative_box,
)
from continuous_learning.data.formats.boxes import PIXEL_DIGITS, VOC_FOLDER, BoxImage, number
from continuous_learning.data.formats.cvat import cvat_xml, parse_xml
from continuous_learning.data.media.image_records import EXTENSIONS, Candidate
from continuous_learning.labeling.boxes.boxes import FLAGS
from continuous_learning.projects.project_models import ProjectClass

FILE_MAX = 64 * 1024 * 1024  # an XML larger than this is not read


ROOT_TAG = "annotation"


POLYGON_TAGS: frozenset[str] = frozenset({"polygon", "segmentation"})


SIBLING_FOLDERS: tuple[str, ...] = ("images", "JPEGImages")


def _text(element: ElementTree.Element, tag: str) -> str:
    """Read the text of a child.

    Args:
        element: the parent.
        tag: the name of the child.

    Returns:
        The text without spaces around it, empty when there is no such child.
    """
    return (element.findtext(tag) or "").strip()


def _corners(element: ElementTree.Element, size: tuple[int, int], name: str) -> RawBox | str:
    """Turn the ``<bndbox>`` of an ``<object>`` into a box.

    Args:
        element: the ``<bndbox>``.
        size: the size of the image in pixels.
        name: the class name.

    Returns:
        The box, or ``box_invalid`` when a corner is missing or not a finite number.
    """
    try:
        left, top, right, bottom = (float(_text(element, key)) for key in ("xmin", "ymin", "xmax", "ymax"))
    except ValueError:
        return INVALID
    if any(value != value or abs(value) == float("inf") for value in (left, top, right, bottom)):
        return INVALID
    return RawBox(name, relative_box(left, top, right - left, bottom - top, size))


def object_box(element: ElementTree.Element, size: tuple[int, int]) -> RawBox | str:
    """Turn an ``<object>`` into a box, or say why it is not one.

    Args:
        element: the ``<object>``.
        size: the size of the image in pixels.

    Returns:
        The box, ``box_shape`` for an object drawn as a polygon, or ``box_invalid``.
    """
    corners = element.find("bndbox")
    if corners is None:
        return SHAPE if any(element.find(tag) is not None for tag in POLYGON_TAGS) else INVALID
    name = _text(element, "name")
    made = _corners(corners, size, name)
    if isinstance(made, str) or not name:
        return INVALID
    return replace(made, flags=read_flags({flag: _text(element, flag) for flag in FLAGS}))


def source_files(path: Path, suffix: str) -> tuple[Path, list[Path]]:
    """List the annotation files of a source, one per image.

    Args:
        path: the folder (searched in all its subfolders) or the file.
        suffix: the extension of the files, with the dot and in lower case (``.xml``).

    Returns:
        The folder the names in the report are relative to, and the files, in order.

    Raises:
        BoxFileNotReadable: if the path is neither a file nor a folder.
    """
    if path.is_file():
        return path.parent, [path]
    if not path.is_dir():
        raise BoxFileNotReadable(str(path))
    found: list[Path] = []
    for folder, subfolders, files in os.walk(path):
        subfolders[:] = sorted(name for name in subfolders if not name.startswith("."))
        found.extend(
            Path(folder) / name
            for name in sorted(files)
            if name.lower().endswith(suffix) and not name.startswith("._")
        )
    return path, found


def image_index(root: Path, images_folder: Path | None) -> ImageIndex:
    """Make the finder of the images of a source with one annotation file per image.

    Args:
        root: the folder of the annotation files.
        images_folder: the folder of the images when the person named one, or None.

    Returns:
        The finder: the folder of the images, the folder of the files, then ``images`` and ``JPEGImages`` next
        to it.
    """
    roots = [*([images_folder] if images_folder is not None else []), root]
    roots.extend(root.parent / name for name in SIBLING_FOLDERS if (root.parent / name).is_dir())
    return ImageIndex(roots)


def find_image(index: ImageIndex, root: Path, source: Path, named: str) -> Path | str | None:
    """Find the image an annotation file describes.

    Args:
        index: the finder of the images.
        root: the folder of the annotation files.
        source: the annotation file.
        named: the file name or path the annotation gives for its image (may be empty).

    Returns:
        The file; the name that was looked for when more than one file has it (ambiguous); or None. The name
        is tried first, then the stem of the annotation file with the extension of the name, then with each
        image extension.
    """
    folder = source.parent.relative_to(root).as_posix()
    candidates = [name for name in (named, f"{source.stem}{Path(named).suffix}" if named else "") if name]
    candidates.extend(f"{source.stem}{extension}" for extension in sorted(EXTENSIONS))
    for name in candidates:
        found = index.find(f"{folder}/{name}" if folder != "." else name)
        if found is not None and found.suffix.lower() in EXTENSIONS:
            return found
    return named if named and index.is_ambiguous(named) else None


def _read(xml: Path) -> ElementTree.Element:
    """Read an XML file of a VOC source.

    Args:
        xml: the file.

    Returns:
        Its ``<annotation>`` element.

    Raises:
        BoxFileNotReadable: if the file is too large, is not XML or is not a VOC annotation.
        BoxFileUnsafe: if it declares a DOCTYPE or an entity.
    """
    try:
        if xml.stat().st_size > FILE_MAX:
            raise BoxFileNotReadable(str(xml))
        root = parse_xml(xml)
    except (OSError, expat.ExpatError) as error:
        raise BoxFileNotReadable(str(xml)) from error
    if root.tag != ROOT_TAG:
        raise BoxFileNotReadable(str(xml))
    return root


def scan_voc(path: Path, images_folder: Path | None = None) -> BoxScan:
    """Read Pascal VOC XML: the images the files describe that exist, with their boxes.

    Args:
        path: a folder of XML files (searched in all its subfolders) or one XML file.
        images_folder: the folder of the images when they are not beside the XML files, or None.

    Returns:
        The scan; a file whose image is not found is in ``missing`` (by the name it gives, or the name of the
        XML when it gives none), one that matches several files in ``ambiguous``, one that cannot be read in
        ``unreadable``.

    Raises:
        BoxFileNotReadable: if the source is one file that cannot be read.
        BoxFileUnsafe: if a file declares a DOCTYPE or an entity.
    """
    root, files = source_files(path, ".xml")
    index = image_index(root, images_folder)
    by_file: dict[Path, ImageBoxes] = {}
    missing: list[str] = []
    ambiguous: list[str] = []
    unreadable: list[str] = []
    for xml in files:
        try:
            element = _read(xml)
        except BoxFileNotReadable:
            if path.is_file():
                raise
            unreadable.append(xml.relative_to(root).as_posix())
            continue
        found = find_image(index, root, xml, _text(element, "filename"))
        size = image_size(found) if isinstance(found, Path) else None
        if not isinstance(found, Path) or size is None:
            label = _text(element, "filename") or xml.name
            (ambiguous if isinstance(found, str) else missing).append(label)
            continue
        entry = by_file.setdefault(found, ImageBoxes(Candidate(found, found.name, str(found.parent))))
        for item in element.findall("object"):
            made = object_box(item, size)
            if isinstance(made, str):
                entry.refused.append(made)
            else:
                entry.boxes.append(made)
    ordered = sorted(by_file.values(), key=lambda entry: str(entry.candidate.path))
    return BoxScan(VOC, ordered, [], missing, ambiguous=ambiguous, unreadable=unreadable)


DEPTH = "3"


def voc_path(image: BoxImage) -> PurePosixPath:
    """Give where the XML file of an image goes.

    Args:
        image: the image.

    Returns:
        ``annotations/<stem>.xml`` (the stem of the image file).
    """
    return PurePosixPath(VOC_FOLDER, f"{PurePosixPath(image.name).stem}.xml")


def voc_text(image: BoxImage, classes: Sequence[ProjectClass]) -> str | None:
    """Build the XML file of an image.

    Args:
        image: the image.
        classes: the classes of the annotation type (a box names its class by position).

    Returns:
        The XML text (UTF-8 declaration, indented): the ``<filename>`` and ``<size>`` of the image and an
        ``<object>`` per box; None when the image has no file: nobody labelled it.
    """
    if not image.boxes and not image.complete:
        return None
    root = ElementTree.Element("annotation")
    ElementTree.SubElement(root, "folder").text = "images"
    ElementTree.SubElement(root, "filename").text = image.name
    size = ElementTree.SubElement(root, "size")
    for tag, text in (("width", str(image.width)), ("height", str(image.height)), ("depth", DEPTH)):
        ElementTree.SubElement(size, tag).text = text
    ElementTree.SubElement(root, "segmented").text = "0"
    for index, (class_number, (x, y, width, height)) in enumerate(image.boxes):
        item = ElementTree.SubElement(root, "object")
        on = image.flags_at(index)
        for tag, text in (
            ("name", classes[class_number].name),
            ("pose", "Unspecified"),
            ("truncated", "1" if "truncated" in on else "0"),
            ("difficult", "1" if "difficult" in on else "0"),
            *((("occluded", "1"),) if "occluded" in on else ()),
        ):
            ElementTree.SubElement(item, tag).text = text
        corners = ElementTree.SubElement(item, "bndbox")
        left, top = x * image.width, y * image.height
        for tag, value in (
            ("xmin", left),
            ("ymin", top),
            ("xmax", left + width * image.width),
            ("ymax", top + height * image.height),
        ):
            ElementTree.SubElement(corners, tag).text = number(value, PIXEL_DIGITS)
    return cvat_xml(root)
