"""The files of an export with boxes: COCO, YOLO, CVAT XML and Pascal VOC, built from the boxes of each image.

Every function takes the images already placed in the export (``BoxImage``: the file name, its size and its
boxes) and the classes of the annotation type, and returns the text of the file (or the files) to write. The
folder layout, the copying and the rollback are those of ``dataset_export.py``.

Layout of an export (``images/`` holds the originals, flat, with the names they were imported with)::

    coco   annotations.json            images, annotations (``bbox`` in pixels), categories (ids from 1)
    yolo   labels/<stem>.txt           one line ``class cx cy w h`` (relative) per box; classes.txt, data.yaml
    cvat   annotations.xml             CVAT for images 1.1, one ``<box>`` per box (corners in pixels)
    voc    annotations/<stem>.xml      Pascal VOC, one file per labelled image (``box_voc.py``)
    labelme annotations/<stem>.json    LabelMe, one file per labelled image, a ``rectangle`` per box
    (``labelme.py``)

The formats read back by the import (``importing/box_*.py``): exporting and importing again gives the same
boxes (the coordinates are written with enough digits to come back to the same ``1e-6`` of the image). What a
format cannot say is lost: ``complete`` and ``absent`` exist only as an empty YOLO label file (an image with
no box that is ``complete``) as an XML with no object in VOC and as a JSON with no shape in LabelMe; COCO and
CVAT list such an image with no
annotation and the import does not mark it complete. An image nobody labelled has no label file in YOLO, no
annotation in COCO, no shape in CVAT and no XML or JSON in VOC and LabelMe.
Boxes kept as a reference to measure are never exported: they are not the labels of the project.
"""

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Protocol
from xml.etree import ElementTree

from continuous_learning.labeling.boxes.boxes import FLAGS
from continuous_learning.projects.project_models import ProjectClass

COCO = "coco"
YOLO = "yolo"
CVAT = "cvat"
VOC = "voc"
LABELME = "labelme"
FORMATS: tuple[str, ...] = (COCO, YOLO, CVAT, VOC, LABELME)
COCO_FILE = "annotations.json"
CVAT_FILE = "annotations.xml"
VOC_FOLDER = "annotations"
LABELME_FOLDER = "annotations"
YOLO_LABELS = "labels"
YOLO_CLASSES = "classes.txt"
YOLO_YAML = "data.yaml"
PIXEL_DIGITS = 6  # a pixel coordinate keeps 1e-6 px, so dividing by the size comes back to 1e-6 of the image
RELATIVE_DIGITS = 8  # a YOLO value: the centre of a box with 1e-6 sides is exact to 5e-7
CVAT_VERSION = "1.1"
CVAT_ATTRIBUTES: tuple[str, ...] = ("truncated", "difficult")  # the flags CVAT keeps as attributes

Box = tuple[int, tuple[float, float, float, float]]


class NamedImage(Protocol):
    """An image of an export, for what only needs its file name (a ``BoxImage`` or a ``ShapeImage``)."""

    @property
    def name(self) -> str:
        """The file name in ``images/``."""


@dataclass(frozen=True)
class BoxImage:
    """An image of the export with its boxes.

    Attributes:
        name: the file name in ``images/`` (also what the annotation files call it).
        width: the width of the image in pixels.
        height: the height of the image in pixels.
        boxes: ``(class number, bbox)`` of each box, the number being the position of the class in the classes
            (from 0) and ``bbox`` relative ``x, y, width, height``.
        labeled: True when the image has a label (a box, ``complete`` or ``absent``).
        complete: True when every object of the image is drawn.
        flags: the flags that are on for each box, in the order of ``boxes`` (empty: none has any).
    """

    name: str
    width: int
    height: int
    boxes: Sequence[Box] = field(default_factory=tuple)
    labeled: bool = False
    complete: bool = False
    flags: Sequence[frozenset[str]] = field(default_factory=tuple)

    def flags_at(self, index: int) -> frozenset[str]:
        """Give the flags of one box.

        Args:
            index: the position of the box in ``boxes``.

        Returns:
            The flags that are on (``occluded``, ``truncated``, ``difficult``); none when the image has none.
        """
        return self.flags[index] if index < len(self.flags) else frozenset()


def pixels(value: float) -> float:
    """Round a pixel coordinate.

    Args:
        value: the coordinate in pixels.

    Returns:
        The value with ``PIXEL_DIGITS`` decimals (``12.5`` stays ``12.5``).
    """
    return round(value, PIXEL_DIGITS)


def number(value: float, digits: int) -> str:
    """Write a number with at most ``digits`` decimals and no trailing zeros.

    Args:
        value: the number.
        digits: the most decimals.

    Returns:
        For example ``0.25`` for ``0.250000``; never an exponent.
    """
    text = f"{value:.{digits}f}".rstrip("0").rstrip(".")
    return text if text not in ("", "-0") else "0"


def coco_text(images: Sequence[BoxImage], classes: Sequence[ProjectClass], project: str) -> str:
    """Build ``annotations.json`` (COCO).

    Args:
        images: the images of the export, in order.
        classes: the classes of the annotation type; ``category_id`` is the position plus one.
        project: the name of the project (for the ``info`` block).

    Returns:
        The JSON text (UTF-8, indented). Every image is listed; an annotation is ``iscrowd: 0`` with its
        ``area`` and, for a box with flags, ``attributes`` (``{"occluded": true, ...}``).
    """
    listed: list[dict[str, object]] = []
    annotations: list[dict[str, object]] = []
    for position, image in enumerate(images, 1):
        listed.append({"id": position, "file_name": image.name, "width": image.width, "height": image.height})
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
        "categories": [{"id": number_ + 1, "name": item.name} for number_, item in enumerate(classes)],
    }
    return json.dumps(data, ensure_ascii=False, indent=1) + "\n"


def yolo_line(class_number: int, bbox: tuple[float, float, float, float]) -> str:
    """Write one line of a YOLO label file.

    Args:
        class_number: the class number (from 0).
        bbox: relative ``x, y, width, height``.

    Returns:
        ``class cx cy w h`` with the coordinates relative to the image.
    """
    x, y, width, height = bbox
    values = (x + width / 2, y + height / 2, width, height)
    return " ".join([str(class_number), *(number(value, RELATIVE_DIGITS) for value in values)])


def yolo_label(image: BoxImage) -> str | None:
    """Build the label file of an image.

    Args:
        image: the image.

    Returns:
        The text (one line per box, empty for an image marked complete with no box), or None when the image
        has no label file: nobody labelled it, or its label says nothing a YOLO file can say.
    """
    if image.boxes:
        return "".join(f"{yolo_line(class_number, bbox)}\n" for class_number, bbox in image.boxes)
    return "" if image.complete else None


def yolo_classes(classes: Sequence[ProjectClass]) -> str:
    """Build ``classes.txt``.

    Args:
        classes: the classes of the annotation type.

    Returns:
        One name per line.
    """
    return "".join(f"{item.name}\n" for item in classes)


def yaml_text(value: str) -> str:
    r"""Quote a text for a YAML double-quoted scalar.

    Args:
        value: the text.

    Returns:
        The text in double quotes with ``\\`` and ``"`` escaped.
    """
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def yolo_yaml(classes: Sequence[ProjectClass]) -> str:
    """Build ``data.yaml`` (the dataset file Ultralytics-style tools read).

    Args:
        classes: the classes of the annotation type.

    Returns:
        The YAML: the folder (``.``), ``train`` and ``val`` (both ``images``, the export is not split) and
        ``names`` as a map of number to name.
    """
    names = "".join(f"  {position}: {yaml_text(item.name)}\n" for position, item in enumerate(classes))
    return f"path: .\ntrain: images\nval: images\nnames:\n{names}"


def yolo_split_yaml(classes: Sequence[ProjectClass], parts: Sequence[str]) -> str:
    """Build the ``data.yaml`` of a training set split into parts (``<part>/images`` and ``<part>/labels``).

    Args:
        classes: the classes of the annotation type.
        parts: the parts that have images (``train``, ``val``, ``test``), in that order.

    Returns:
        The YAML: the folder (``.``), ``<part>: <part>/images`` for each part and ``names`` as a map of number
        to name (the trainer finds the labels by replacing ``images`` with ``labels`` in each path).
    """
    names = "".join(f"  {position}: {yaml_text(item.name)}\n" for position, item in enumerate(classes))
    folders = "".join(f"{part}: {part}/images\n" for part in parts)
    return f"path: .\n{folders}names:\n{names}"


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


def cvat_text(images: Sequence[BoxImage], classes: Sequence[ProjectClass], project: str, stamp: str) -> str:
    """Build ``annotations.xml`` ("CVAT for images 1.1").

    Args:
        images: the images of the export, in order.
        classes: the classes of the annotation type (the labels of the task).
        project: the name of the project (the name of the task).
        stamp: the time of the export, ISO 8601 UTC.

    Returns:
        The XML text (UTF-8 declaration, indented). Every image is an ``<image>``; its boxes are ``<box>``
        with ``label``, the corners in pixels, ``occluded`` (1 when flagged), ``source`` ``manual`` and an
        ``<attribute>`` for each of ``truncated`` and ``difficult`` that is on.
    """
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


def label_path(image: NamedImage) -> PurePosixPath:
    """Give where the YOLO label file of an image goes, for boxes and shapes alike.

    Args:
        image: the image (a ``BoxImage`` or a ``ShapeImage``).

    Returns:
        ``labels/<stem>.txt`` (the stem of the image file).
    """
    return PurePosixPath(YOLO_LABELS, f"{PurePosixPath(image.name).stem}.txt")
