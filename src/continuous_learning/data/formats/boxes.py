"""The files of an export with boxes: COCO, YOLO, CVAT XML and Pascal VOC, built from the boxes of each image.

Every function takes the images already placed in the export (``BoxImage``: the file name, its size and its
boxes) and the classes of the annotation type, and returns the text of the file (or the files) to write. The
folder layout, the copying and the rollback are those of ``dataset_export.py``.

Layout of an export (``images/`` holds the originals, flat, with the names they were imported with)::

    coco   annotations.json            images, annotations (``bbox`` in pixels), categories (ids from 1)
    yolo   labels/<stem>.txt           one line ``class cx cy w h`` (relative) per box; classes.txt, data.yaml
    cvat   annotations.xml             CVAT for images 1.1, one ``<box>`` per box (corners in pixels)
    voc    annotations/<stem>.xml      Pascal VOC, one file per labelled image (``voc.py``)
    labelme annotations/<stem>.json    LabelMe, one file per labelled image, a ``rectangle`` per box
    (``labelme.py``)

The formats read back by the import (``importing/box_*.py``): exporting and importing again gives the same
boxes (the coordinates are written with enough digits to come back to the same ``1e-6`` of the image). What a
format cannot say is lost: ``complete`` and ``absent`` exist only as an empty YOLO label file (an image with
no box that is ``complete``), as an XML with no object in VOC, as a JSON with no shape in LabelMe and as an
image with no annotation in COCO and CVAT. An image nobody labelled has no label file in YOLO (another tool
reads it as a background image), is not listed in COCO or CVAT and has no XML or JSON in VOC and LabelMe; the
``manifest.json`` of the export lists it, with the images in progress, so an import of the export keeps it
unlabeled (``export_marks.py``).
Boxes kept as a reference to measure are never exported: they are not the labels of the project.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Protocol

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


def label_path(image: NamedImage) -> PurePosixPath:
    """Give where the YOLO label file of an image goes, for boxes and shapes alike.

    Args:
        image: the image (a ``BoxImage`` or a ``ShapeImage``).

    Returns:
        ``labels/<stem>.txt`` (the stem of the image file).
    """
    return PurePosixPath(YOLO_LABELS, f"{PurePosixPath(image.name).stem}.txt")
