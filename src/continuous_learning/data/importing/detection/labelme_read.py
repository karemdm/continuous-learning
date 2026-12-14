"""Reading the LabelMe JSON files of a source: one file per image, with ``shapes`` in pixels.

Boxes (``box_labelme.py``) and polygons (``segmentation/shape_labelme.py``) are read from the same files, so
what is common is here: which files, which image each describes and what its shapes are.

The source is a folder (every ``.json`` under it) or one file. A file is ``{"imagePath": "a.jpg",
"shapes": [{"label": "cat", "shape_type": "rectangle", "points": [[x1, y1], [x2, y2]]}, ...]}``. The image is
the ``imagePath`` looked for like the image of a VOC file (``find_image``); ``imageData`` (the picture inside
the file) is never needed and never decoded, and ``imageWidth`` and ``imageHeight`` are never trusted: the
size is read from the image. A shape with no ``shape_type`` is a polygon, as LabelMe writes it.

A file that is too large, is not JSON, is not an object with a list of ``shapes`` is not an error of a folder:
it is named in ``unreadable`` (relative to the folder) and skipped; a source that is one such file is refused.
Two files that describe one image have their shapes joined.
"""

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from continuous_learning.core.errors_data import BoxFileNotReadable
from continuous_learning.data.importing.detection.box_scan import ImageIndex, Size, image_size, read_flags
from continuous_learning.data.importing.detection.box_voc import find_image, image_index, source_files
from continuous_learning.data.media.image_records import Candidate

FILE_MAX = 512 * 1024 * 1024  # a file larger than this is not read (it may hold the picture as text)
POLYGON = "polygon"
RECTANGLE = "rectangle"

Point = tuple[float, float]


@dataclass(frozen=True)
class LabelmeShape:
    """A shape of a LabelMe file.

    Attributes:
        label: the class name, stripped (empty when the file gives none).
        kind: the ``shape_type`` (``polygon`` when the file gives none): ``rectangle``, ``polygon``,
        ``circle``,
            ``line``, ``point``, ``linestrip``, ``mask``...
        points: the points in pixels, or None when they are not a list of pairs of finite numbers.
        flags: the flags the shape says are on (its ``flags`` object).
    """

    label: str
    kind: str
    points: tuple[Point, ...] | None
    flags: frozenset[str] = frozenset()


@dataclass
class LabelmeImage:
    """An image the LabelMe files describe.

    Attributes:
        candidate: the image file.
        size: ``(width, height)`` of the image as the app shows it.
        shapes: the shapes of its files, in order.
    """

    candidate: Candidate
    size: Size
    shapes: list[LabelmeShape] = field(default_factory=list)


@dataclass(frozen=True)
class LabelmeSource:
    """What a LabelMe source holds.

    Attributes:
        images: the images found, by path.
        missing: the images the files describe that were not found (by the name they give).
        ambiguous: the ones whose name matches several files.
        unreadable: the files that cannot be read, relative to the folder.
    """

    images: list[LabelmeImage]
    missing: list[str]
    ambiguous: list[str]
    unreadable: list[str]


def _points(raw: Any) -> tuple[Point, ...] | None:
    """Read the ``points`` of a shape.

    Args:
        raw: the value in the file.

    Returns:
        The points, or None when they are not a list of ``[x, y]`` with finite numbers.
    """
    if not isinstance(raw, list):
        return None
    found: list[Point] = []
    for item in raw:
        if not isinstance(item, list) or len(item) != 2:
            return None
        if any(isinstance(value, bool) or not isinstance(value, int | float) for value in item):
            return None
        x, y = float(item[0]), float(item[1])
        if not (math.isfinite(x) and math.isfinite(y)):
            return None
        found.append((x, y))
    return tuple(found)


def _shape(raw: Any) -> LabelmeShape:
    """Read one entry of ``shapes``.

    Args:
        raw: the value in the file.

    Returns:
        The shape; one that is not an object has no label and no points.
    """
    if not isinstance(raw, dict):
        return LabelmeShape("", "", None)
    label = raw.get("label")
    kind = raw.get("shape_type")
    return LabelmeShape(
        label.strip() if isinstance(label, str) else "",
        kind.strip().lower() if isinstance(kind, str) and kind.strip() else POLYGON,
        _points(raw.get("points")),
        read_flags(raw.get("flags") if isinstance(raw.get("flags"), dict) else None),
    )


def read_file(path: Path) -> tuple[str, list[LabelmeShape]]:
    """Read a LabelMe file.

    Args:
        path: the file.

    Returns:
        The ``imagePath`` it gives (empty when none) and its shapes.

    Raises:
        BoxFileNotReadable: if the file is too large, is not JSON or has no list of ``shapes``.
    """
    try:
        if path.stat().st_size > FILE_MAX:
            raise BoxFileNotReadable(str(path))
        data = json.loads(path.read_bytes())
    except (OSError, ValueError) as error:  # ValueError: not JSON, not UTF-8
        raise BoxFileNotReadable(str(path)) from error
    if not isinstance(data, dict) or not isinstance(data.get("shapes"), list):
        raise BoxFileNotReadable(str(path))
    named = data.get("imagePath")
    return (named.strip() if isinstance(named, str) else ""), [_shape(item) for item in data["shapes"]]


def read_labelme(path: Path, images_folder: Path | None = None) -> LabelmeSource:
    """Read a folder of LabelMe files or one file.

    Args:
        path: the folder (searched in all its subfolders) or the file.
        images_folder: the folder of the images when they are not beside the files, or None.

    Returns:
        The images found with their shapes, and what was not found or not readable.

    Raises:
        BoxFileNotReadable: if the source is one file that cannot be read, or does not exist.
    """
    root, files = source_files(path, ".json")
    index: ImageIndex = image_index(root, images_folder)
    by_file: dict[Path, LabelmeImage] = {}
    missing: list[str] = []
    ambiguous: list[str] = []
    unreadable: list[str] = []
    for file in files:
        try:
            named, shapes = read_file(file)
        except BoxFileNotReadable:
            if path.is_file():
                raise
            unreadable.append(file.relative_to(root).as_posix())
            continue
        found = find_image(index, root, file, named)
        size = image_size(found) if isinstance(found, Path) else None
        if not isinstance(found, Path) or size is None:
            (ambiguous if isinstance(found, str) else missing).append(named or file.name)
            continue
        entry = by_file.setdefault(found, LabelmeImage(Candidate(found, found.name, str(found.parent)), size))
        entry.shapes.extend(shapes)
    return LabelmeSource(
        sorted(by_file.values(), key=lambda item: str(item.candidate.path)), missing, ambiguous, unreadable
    )
