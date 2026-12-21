"""The LabelMe format: one JSON per image with ``shapes`` in pixels, read and written.

Boxes are ``rectangle`` shapes and polygons are ``polygon`` shapes.

**Reading** (``read_labelme``, then ``scan_labelme`` and ``scan_labelme_shapes``). The source is a folder
(every ``.json`` under it) or one file. A file is ``{"imagePath": "a.jpg", "shapes": [{"label": "cat",
"shape_type": "rectangle", "points": [[x1, y1], [x2, y2]]}, ...]}``. The image is the ``imagePath`` looked for
like the image of a VOC file (``voc.find_image``); ``imageData`` is never decoded, and ``imageWidth`` and
``imageHeight`` are never trusted: the size is read from the image. A shape with no ``shape_type`` is a
polygon, as LabelMe writes it. A file that is too large, is not JSON or is not an object with a list of
``shapes`` is named in ``unreadable`` and skipped; a source that is one such file is refused. Two files that
describe one image have their shapes joined.

For boxes, a ``rectangle`` is two opposite corners (the box is the one they span) and any other shape is
refused (``box_shape``); a rectangle with no label or with points that are not two pairs of numbers is
``box_invalid``. The ``flags`` of a shape (``occluded``, ``truncated``, ``difficult``) give the flags of the
box. For polygons, a ``polygon`` is a region and any other shape is refused (``shape_kind``); one with no
label or fewer than three points is ``shape_invalid``. The shapes keep the order of the file.

**Writing** (``labelme_path``, ``labelme_boxes_text`` and ``labelme_shapes_text``).
``annotations/<stem>.json``, one file per labelled image: ``imagePath`` (``../images/<name>``),
``imageData`` null, the size and the ``shapes``. A polygon with holes is one polygon with each hole joined to
the outer ring by a seam, and a mask is traced into one polygon per part, so filled with the even-odd rule
they cover the same pixels. An image nobody labelled has no file; one marked ``complete`` with no shape has a
file with an empty list of ``shapes``. Coordinates keep the digits that come back to the same ``1e-6`` of
the image.
"""

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from continuous_learning.core.errors_data import BoxFileNotReadable
from continuous_learning.data.formats.box_scan import (
    INVALID,
    LABELME,
    SHAPE,
    BoxScan,
    ImageBoxes,
    ImageIndex,
    RawBox,
    Size,
    image_size,
    read_flags,
    relative_box,
)
from continuous_learning.data.formats.boxes import LABELME_FOLDER, PIXEL_DIGITS, BoxImage, pixels
from continuous_learning.data.formats.shape_scan import (
    RINGS,
    SHAPE_INVALID,
    SHAPE_KIND,
    ImageShapes,
    RawShape,
    ShapeScan,
    relative_ring,
)
from continuous_learning.data.formats.shapes import ShapeImage, outlines
from continuous_learning.data.formats.voc import find_image, image_index, source_files
from continuous_learning.labeling.boxes.boxes import FLAGS
from continuous_learning.projects.image_records import Candidate
from continuous_learning.projects.project_models import ProjectClass

VERSION = "5.5.0"


IMAGES = "../images"


def labelme_path(image: BoxImage | ShapeImage) -> PurePosixPath:
    """Give where the JSON file of an image goes.

    Args:
        image: the image (of boxes or of shapes).

    Returns:
        ``annotations/<stem>.json`` (the stem of the image file).
    """
    return PurePosixPath(LABELME_FOLDER, f"{PurePosixPath(image.name).stem}.json")


def _shape(
    label: str, kind: str, points: Sequence[tuple[float, float]], on: frozenset[str] = frozenset()
) -> dict[str, object]:
    """Build one entry of ``shapes``.

    Args:
        label: the class name.
        kind: ``rectangle`` or ``polygon``.
        points: the points in pixels.
        on: the flags that are on (written in the ``flags`` of the shape).

    Returns:
        The entry.
    """
    return {
        "label": label,
        "points": [[round(x, PIXEL_DIGITS), round(y, PIXEL_DIGITS)] for x, y in points],
        "group_id": None,
        "description": "",
        "shape_type": kind,
        "flags": {name: True for name in FLAGS if name in on},
    }


def _document(image: BoxImage | ShapeImage, shapes: list[dict[str, object]]) -> str:
    """Write the JSON of an image.

    Args:
        image: the image.
        shapes: its entries.

    Returns:
        The JSON text (UTF-8, indented).
    """
    data: dict[str, object] = {
        "version": VERSION,
        "flags": {},
        "shapes": shapes,
        "imagePath": f"{IMAGES}/{image.name}",
        "imageData": None,
        "imageHeight": image.height,
        "imageWidth": image.width,
    }
    return json.dumps(data, ensure_ascii=False, indent=2) + "\n"


def labelme_boxes_text(image: BoxImage, classes: Sequence[ProjectClass]) -> str | None:
    """Build the JSON file of an image of boxes.

    Args:
        image: the image.
        classes: the classes of the annotation type (a box names its class by position).

    Returns:
        The JSON text with a ``rectangle`` per box; None when the image has no file: nobody labelled it.
    """
    if not image.boxes and not image.complete:
        return None
    shapes = []
    for index, (class_number, (x, y, width, height)) in enumerate(image.boxes):
        left, top = x * image.width, y * image.height
        corners = [(left, top), (left + width * image.width, top + height * image.height)]
        shapes.append(_shape(classes[class_number].name, "rectangle", corners, image.flags_at(index)))
    return _document(image, shapes)


def labelme_shapes_text(image: ShapeImage, classes: Sequence[ProjectClass]) -> str | None:
    """Build the JSON file of an image of polygons and masks.

    Args:
        image: the image.
        classes: the classes of the annotation type.

    Returns:
        The JSON text with a ``polygon`` per polygon (per part for a mask); None when nobody labelled it.

    Raises:
        DamagedFile: if the file of a mask cannot be read.
    """
    if not image.shapes and not image.complete:
        return None
    shapes = []
    for item in image.shapes:
        for ring in outlines(item, image.width, image.height):
            points = [(pixels(x * image.width), pixels(y * image.height)) for x, y in ring]
            shapes.append(_shape(classes[item.class_number].name, "polygon", points, item.flags))
    return _document(image, shapes)


LABELME_FILE_MAX = 512 * 1024 * 1024  # a file larger than this is not read (it may hold the picture as text)
APP_MANIFEST = "manifest.json"  # at the top of an export of this app (``export.plan.MANIFEST_FILE``)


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


def _read_shape(raw: Any) -> LabelmeShape:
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
        if path.stat().st_size > LABELME_FILE_MAX:
            raise BoxFileNotReadable(str(path))
        data = json.loads(path.read_bytes())
    except (OSError, ValueError) as error:  # ValueError: not JSON, not UTF-8
        raise BoxFileNotReadable(str(path)) from error
    if not isinstance(data, dict) or not isinstance(data.get("shapes"), list):
        raise BoxFileNotReadable(str(path))
    named = data.get("imagePath")
    return (named.strip() if isinstance(named, str) else ""), [_read_shape(item) for item in data["shapes"]]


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
    if path.is_dir():  # the manifest of an export of this app is not an annotation file
        files = [file for file in files if not (file.parent == root and file.name == APP_MANIFEST)]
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
