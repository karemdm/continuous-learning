"""The Pascal VOC files of an export with boxes: one XML per image.

Layout (the images are in ``images/``, written by the export)::

    annotations/<stem>.xml     one file per labelled image: ``<annotation>`` with the file name, the size and
                               one ``<object>`` per box (``name`` and ``bndbox`` in pixels)

An image nobody labelled has no XML file; one marked complete with no box has a file with no ``<object>``
(the import marks it complete again, as with an empty YOLO label file). The corners are written in pixels of
the image with the digits that come back to the same ``1e-6`` of the image, with no offset: ``xmin`` is the
left edge and ``xmax`` the right edge of the box. ``truncated`` and ``difficult`` are 1 for a box with that
flag and 0 otherwise, and ``occluded`` is written (as 1) only for an occluded box; the depth is written as 3
(the app does not keep it). The reader is ``importing/detection/box_voc.py``.
"""

from collections.abc import Sequence
from pathlib import PurePosixPath
from xml.etree import ElementTree

from continuous_learning.data.formats.boxes import (
    PIXEL_DIGITS,
    VOC_FOLDER,
    BoxImage,
    cvat_xml,
    number,
)
from continuous_learning.projects.project_models import ProjectClass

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
