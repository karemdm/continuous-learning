"""What a reader of polygons and masks found, and how each shape becomes the pixels of the image.

Five sources are read, each by the module of its format: COCO (``coco.py``: polygons, uncompressed and
compressed RLE, ``iscrowd``), YOLO-seg (``yolo.py``: normalised polygon lines), CVAT XML 1.1 (``cvat.py``:
``<polygon>`` and ``<mask>``), LabelMe JSON (``labelme.py``: ``polygon`` shapes) and a folder of mask PNG
files next to the images (``masks.py``: a class per pixel value). All turn their source into a
``ShapeScan``: for each image found, the shapes with the *name* of their class, in the order the source gives
them (``order``), and the reason of each shape refused.
The rest of the import is shared (``shape_import.py``).

A shape keeps its geometry as the source wrote it (``kind`` and ``data``) and is turned into pixels only when
needed (``scanned_shape_mask``), with the size the image really has: a 5,000 image COCO file is not held as
masks in memory. The kinds are:

- ``rings``: one or more polygons relative to the image (the parts of one COCO object are joined; inside one
  ring the even-odd rule decides);
- ``coco_rle``: a COCO run-length (``counts`` a list, or the compressed string of the COCO API);
- ``cvat_mask``: the run-length of a CVAT ``<mask>`` inside its box (row by row, background first);
- ``values``: the pixels of a mask file with given values.

A shape a reader cannot use is not an error of the import: it is counted with its reason, ``shape_kind`` (a
box, a line, points or another shape that is not a region), ``shape_invalid`` (too few points, numbers that
are not numbers, a run-length that does not fit the image), ``shape_crowd`` (a COCO ``iscrowd`` region, for
a type of instances: it is many objects, not one) and ``shape_empty`` (no pixel inside the image).
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

import numpy as np
from PIL import Image

from continuous_learning.data.formats.box_scan import ImageIndex, Size, image_size
from continuous_learning.data.formats.boxes import COCO, CVAT, LABELME, YOLO
from continuous_learning.labeling.shapes.geometry import Mask, rasterize
from continuous_learning.labeling.shapes.mask_pixels import rle_decode
from continuous_learning.projects.image_records import Candidate

MASKS = "masks"

SHAPE_FORMATS: tuple[str, ...] = (COCO, YOLO, CVAT, MASKS, LABELME)

RINGS = "rings"

COCO_RLE = "coco_rle"

CVAT_MASK = "cvat_mask"

VALUES = "values"

INSTANCE = "instance"  # the pixels of one object id of an instance mask file: one object, whatever its parts

SHAPE_KIND = "shape_kind"

SHAPE_INVALID = "shape_invalid"

SHAPE_CROWD = "shape_crowd"

SHAPE_EMPTY = "shape_empty"

GREY_OR_COLOUR_CHANNELS = (1, 2, 3, 4)  # grey, grey and alpha, colour, colour and alpha

RING_MIN = 3  # vertices of the smallest polygon

RLE_BITS = 5  # bits of a run per character of a compressed COCO run-length

RLE_MORE = 0x20  # the bit that says another character follows

RLE_SIGN = 0x10  # the sign bit of the last character

RLE_BASE = 48  # the character of the value 0

Point = tuple[float, float]

Ring = tuple[Point, ...]

Rings = tuple[Ring, ...]

CvatRuns = tuple[tuple[int, ...], int, int, int, int]  # counts, left, top, width, height

FileValues = tuple[Path, tuple[int, ...]]  # the mask file and the values of the shape

Geometry = Rings | Mapping[str, object] | CvatRuns | FileValues


@dataclass(frozen=True)
class RawShape:
    """A polygon or a mask as the source gave it.

    Attributes:
        name: the class name found (a COCO category, a CVAT label, a YOLO class or a pixel value or its name).
        kind: ``rings``, ``coco_rle``, ``cvat_mask``, ``values`` or ``instance``.
        data: the geometry: the rings relative to the image; the COCO run-length object; ``(counts, left, top,
            width, height)`` of a CVAT mask in pixels; ``(path, values)`` of a mask file (``values`` and
            ``instance``).
        order: the place of the shape in the source (CVAT z-order then document order, COCO annotation id,
            YOLO-seg line, mask value); the order of the objects of the image.
        crowd: True for a COCO ``iscrowd`` region.
        flags: the flags the source says are on; only a polygon keeps them.
    """

    name: str
    kind: str
    data: Geometry
    order: tuple[float, ...] = ()
    crowd: bool = False
    flags: frozenset[str] = frozenset()


@dataclass
class ImageShapes:
    """One image the source lists, with its shapes.

    Attributes:
        candidate: the image file.
        size: ``(width, height)`` of the image as the app shows it.
        shapes: the shapes found, in the order of the source.
        refused: the reason of each shape the reader could not use.
        in_progress: True when the source says the image is not complete (see ``ImageBoxes``).
        role: ``teach``, ``measure`` or None, as for ``ImageBoxes``.
    """

    candidate: Candidate
    size: Size
    shapes: list[RawShape] = field(default_factory=list)
    refused: list[str] = field(default_factory=list)
    in_progress: bool = False
    role: str | None = None


@dataclass(frozen=True)
class ShapeScan:
    """A source of polygons and masks read: the images found, their shapes and what was left out.

    Attributes:
        format: ``coco``, ``yolo``, ``cvat`` or ``masks``.
        images: the images listed that exist, in a stable order.
        names: the class names the source declares (may include a class with no shape).
        missing: the images the source lists whose file was not found (or is not an image), by name.
        unlisted: images of a folder with no label or mask file, or that a COCO file does not list (not
            imported).
        names_file: the file the class names of a folder were read from, or None.
        ambiguous: the images listed whose name matches more than one file (none was taken).
        orphans: label files of a YOLO folder with no image next to them.
        unreadable: the LabelMe or YOLO label files that cannot be read, relative to the folder.
        background: images of a YOLO folder with no label file: background images, imported with no shape.
        unlabeled: images the ``manifest.json`` of an export of this app lists with no label, imported with
            none (``export_marks.py``).
    """

    format: str
    images: list[ImageShapes]
    names: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    unlisted: int = 0
    names_file: str | None = None
    ambiguous: list[str] = field(default_factory=list)
    orphans: int = 0
    unreadable: list[str] = field(default_factory=list)
    background: int = 0
    unlabeled: int = 0


@dataclass
class Located:
    """The images an annotation file names, found or not.

    Attributes:
        index: where the images are looked for.
        by_file: the image of each file found, in the order they were met.
        missing: the names that found no image.
        ambiguous: the names that matched several files.
    """

    index: ImageIndex
    by_file: dict[Path, ImageShapes] = field(default_factory=dict)
    missing: list[str] = field(default_factory=list)
    ambiguous: list[str] = field(default_factory=list)

    def find(self, name: str) -> ImageShapes | None:
        """Find the image an annotation file names and remember it.

        Args:
            name: the name the file gives (``a.jpg`` or ``sub/a.jpg``).

        Returns:
            The image (the same object when two names lead to one file), or None when it was not found (the
            name is then kept in ``missing`` or ``ambiguous``).
        """
        file = self.index.find(name) if name else None
        size = image_size(file) if file is not None else None
        if file is None or size is None:
            ambiguous = file is None and bool(name) and self.index.is_ambiguous(name)
            (self.ambiguous if ambiguous else self.missing).append(name)
            return None
        if file not in self.by_file:
            self.by_file[file] = ImageShapes(Candidate(file, file.name, str(file.parent)), size)
        return self.by_file[file]

    def ordered(self) -> list[ImageShapes]:
        """Give the images found by path, so the order does not depend on the file.

        Returns:
            The images.
        """
        return sorted(self.by_file.values(), key=lambda entry: str(entry.candidate.path))


def relative_ring(numbers: Sequence[object], size: Size) -> Ring | None:
    """Read a flat list ``x1, y1, x2, y2, ...`` into a ring relative to the image.

    Args:
        numbers: the coordinates as the file gives them.
        size: ``(width, height)`` to divide by (the image size for pixels, ``(1, 1)`` for relative values).

    Returns:
        The ring, or None when the values are not an even number of finite numbers with at least 3 points.
    """
    if len(numbers) % 2 or len(numbers) < 2 * RING_MIN:
        return None
    values: list[float] = []
    for item in numbers:
        if isinstance(item, bool) or not isinstance(item, int | float) or not math.isfinite(item):
            return None
        values.append(float(item))
    width, height = size
    return tuple((values[at] / width, values[at + 1] / height) for at in range(0, len(values), 2))


def decode_coco_string(text: str) -> list[int]:
    """Read the compressed run-length of the COCO API (``counts`` as a string) into its runs.

    Each run is written in groups of 5 bits, one character each (value + 48), the low group first; bit 5 says
    another group follows and bit 4 of the last group is the sign. From the third run on, the value is the
    difference with the run two places before.

    Args:
        text: the string.

    Returns:
        The runs, the first one of background.

    Raises:
        ValueError: if the string holds a character outside the code or ends inside a run.
    """
    counts: list[int] = []
    position = 0
    while position < len(text):
        value = shift = 0
        more = True
        while more:
            if position >= len(text):
                raise ValueError("run-length cut short")
            code = ord(text[position]) - RLE_BASE
            if not 0 <= code < 2 * RLE_MORE:
                raise ValueError("not a run-length")
            value |= (code & (RLE_MORE - 1)) << shift
            more = bool(code & RLE_MORE)
            position += 1
            shift += RLE_BITS
            if not more and code & RLE_SIGN:
                value |= -1 << shift
        if len(counts) > 2:
            value += counts[-2]
        counts.append(value)
    return counts


def _coco_mask(rle: object, width: int, height: int) -> Mask:
    """Turn a COCO run-length into the pixels of the image.

    Args:
        rle: ``{"size": [height, width], "counts": [...] or "..."}``.
        width: the width of the image in pixels.
        height: the height of the image in pixels.

    Returns:
        ``(height, width)`` booleans.

    Raises:
        ValueError: if the run-length does not fit the image.
    """
    if not isinstance(rle, Mapping):
        raise ValueError("not a run-length")
    counts = rle.get("counts")
    if isinstance(counts, str):
        rle = {"size": rle.get("size"), "counts": decode_coco_string(counts)}
    try:
        return rle_decode(rle, width, height)
    except Exception as error:  # MaskInvalid: the run-length does not fit the image
        raise ValueError("run-length does not fit the image") from error


def _cvat_mask(data: CvatRuns, width: int, height: int) -> Mask:
    """Turn the run-length of a CVAT ``<mask>`` into the pixels of the image.

    Args:
        data: ``(counts, left, top, box width, box height)``, the runs row by row inside the box.
        width: the width of the image in pixels.
        height: the height of the image in pixels.

    Returns:
        ``(height, width)`` booleans; the part of the box outside the image is cut.

    Raises:
        ValueError: if the box is larger than the image (beyond one pixel of rounding) or the runs do not
            fill it.
    """
    counts, left, top, box_width, box_height = data
    if box_width > width + 1 or box_height > height + 1:
        raise ValueError("box larger than the image")
    if box_width <= 0 or box_height <= 0 or sum(counts) != box_width * box_height:
        raise ValueError("runs do not fill the box")
    values = np.zeros(len(counts), dtype=np.bool_)
    values[1::2] = True
    box = np.repeat(values, counts).reshape((box_height, box_width))
    found: Mask = np.zeros((height, width), dtype=np.bool_)
    x0, y0 = max(left, 0), max(top, 0)
    x1, y1 = min(left + box_width, width), min(top + box_height, height)
    if x0 < x1 and y0 < y1:
        found[y0:y1, x0:x1] = box[y0 - top : y1 - top, x0 - left : x1 - left]
    return found


def scanned_shape_mask(shape: RawShape, width: int, height: int, files: dict[Path, np.ndarray]) -> Mask:
    """Turn a shape into the pixels of the image it belongs to.

    Args:
        shape: the shape.
        width: the width of the image in pixels.
        height: the height of the image in pixels.
        files: the pixel values of the mask files already read, by path (filled here).

    Returns:
        ``(height, width)`` booleans (possibly with no pixel set).

    Raises:
        ValueError: if the geometry does not fit the image (a run-length or a mask file of another size).
        OSError: if a mask file cannot be read.
    """
    if shape.kind == RINGS:
        found: Mask = np.zeros((height, width), dtype=np.bool_)
        for ring in cast(Rings, shape.data):
            found |= rasterize([[(x * width, y * height) for x, y in ring]], width, height)
        return found
    if shape.kind == COCO_RLE:
        return _coco_mask(shape.data, width, height)
    if shape.kind == CVAT_MASK:
        return _cvat_mask(cast(CvatRuns, shape.data), width, height)
    path, wanted = cast(FileValues, shape.data)
    if path not in files:
        files[path] = mask_values(path)
    values = files[path]
    if values.shape != (height, width):
        raise ValueError("mask file of another size")
    return np.isin(values, wanted)


def mask_values(path: Path) -> np.ndarray:
    """Read the pixel values of a mask file.

    Args:
        path: a PNG or TIFF kept as the mask of an image.

    Returns:
        ``(height, width)`` integers: the palette index, the grey level or, in colour, ``r<<16 | g<<8 | b``
        (the alpha channel of a grey or colour picture is left out).

    Raises:
        ValueError: if the picture has colour channels of more than 8 bits, or a layout of channels that is
            neither grey nor colour.
        OSError: if the file cannot be read.
    """
    with Image.open(path) as image:
        pixels = np.asarray(image)
    if pixels.ndim == 2:
        return pixels.astype(np.int64)
    if pixels.ndim != 3 or pixels.shape[2] not in GREY_OR_COLOUR_CHANNELS:
        raise ValueError("mask file with an unknown layout of channels")
    if pixels.shape[2] <= 2:  # grey, grey and alpha
        return pixels[..., 0].astype(np.int64)
    if pixels.dtype.itemsize > 1:
        raise ValueError("colour mask file with more than 8 bits per channel")
    rgb = pixels[..., :3].astype(np.int64)
    return (rgb[..., 0] << 16) | (rgb[..., 1] << 8) | rgb[..., 2]
