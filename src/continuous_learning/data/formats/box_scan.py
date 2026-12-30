"""What a reader of boxes found: the images an annotation file lists, the boxes of each and what was left out.

Five formats are read, each by the module of its format, which also writes it: COCO (``coco.py``), YOLO
(``yolo.py``), CVAT XML for images (``cvat.py``), Pascal VOC (``voc.py``: one XML per image) and LabelMe
(``labelme.py``: one JSON per image). All turn their source into a ``BoxScan``: for each image of the dataset
that was found, the boxes with the *name* of their class and ``bbox`` already relative to the image
(``[x, y, width, height]``, 0 to 1), as in the label store. The rest of the import is shared
(``box_import.py``).

The size an image has is the one the app shows (EXIF orientation applied), read from its header; the size an
annotation file states is never trusted for the conversion. Coordinates are not clamped here: clamping and the
refusal of a degenerate box are done when the import is applied, with the size the project stored.

A box a reader cannot use is not an error of the import but a refused box, counted with its reason:
``box_shape`` (a polygon, a mask or another shape), ``box_invalid``
(not four numbers, a class that is not a number), ``box_unreadable`` (a YOLO label file that is not
text: all of it is refused, and its name is in ``unreadable``), ``box_category_unknown`` (a class id the
source declares no name for, when it declares names at all: the box is left out, no class is made from the
number) and ``box_image_unlisted`` (a COCO annotation of an image the file does not list; counted in
``unlisted_boxes``). ``box_outside`` and ``box_degenerate`` (a side of zero) are counted by the preview; a
box under one pixel comes at apply time.

An image with no box is read as it is (an empty YOLO label file, a COCO image with no annotation, a CVAT image
with no shape): whether it is marked complete is the choice of the import (``all_listed``), not of the reader.
"""

import math
import os
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path, PureWindowsPath
from typing import Any
from xml.etree import ElementTree
from xml.parsers import expat

from continuous_learning.core.errors import AppError
from continuous_learning.core.errors_data import BoxFileUnsafe
from continuous_learning.core.folder_walk import walk_folder
from continuous_learning.data.media.thumbnails import read_image
from continuous_learning.labeling.boxes.boxes import FLAGS
from continuous_learning.projects.image_records import EXTENSIONS, Candidate

SHAPE = "box_shape"

DATASET_FILE_MAX = 1024 * 1024 * 1024  # a file for a whole dataset (COCO, CVAT) larger than this is not read

IMAGE_FILE_MAX = 64 * 1024 * 1024  # one file for one image (Pascal VOC, YOLO) larger than this is not read

INVALID = "box_invalid"

UNREADABLE = "box_unreadable"

UNKNOWN_CATEGORY = "box_category_unknown"

UNLISTED_IMAGE = "box_image_unlisted"

Size = tuple[int, int]


@dataclass(frozen=True)
class RawBox:
    """A box as an annotation file gave it.

    Attributes:
        name: the class name found (a COCO category name, a CVAT label, a YOLO class id or its name).
        bbox: ``x, y, width, height`` relative to the image, not clamped.
        flags: the flags the source says are on (``occluded``, ``truncated``, ``difficult``).
    """

    name: str
    bbox: tuple[float, float, float, float]
    flags: frozenset[str] = frozenset()


@dataclass
class ImageBoxes:
    """One image the annotation file lists, with its boxes.

    Attributes:
        candidate: the image file.
        boxes: the boxes found, in the order of the file.
        refused: the reason of each box the reader could not use.
        in_progress: True when the source says the image is not complete (an export of this app writes
            ``"complete": false`` for an image in progress), so an import never marks it complete.
        role: ``teach`` or ``measure`` when the manifest of an export of this app says which images teach and
            which are kept to measure, else None (``export_marks.py``).
    """

    candidate: Candidate
    boxes: list[RawBox] = field(default_factory=list)
    refused: list[str] = field(default_factory=list)
    in_progress: bool = False
    role: str | None = None


@dataclass(frozen=True)
class BoxScan:
    """An annotation source read: the images found, their boxes and what was left out.

    Attributes:
        format: ``coco``, ``yolo``, ``cvat``, ``voc`` or ``labelme``.
        images: the images listed by the file that exist, in a stable order.
        names: the class names the source declares (may include a class with no box).
        missing: the images the file lists whose file was not found (or is not an image), by name.
        unlisted: images of a folder chosen as YOLO that has no label file at all, or in the folders of a COCO
            file that the file does not list (not imported).
        names_file: the file the class names of a YOLO folder were read from, or None.
        ambiguous: the images the file lists whose name matches more than one file under the folders searched
            (so none was taken); the person picks the folder in the "image folder" field.
        orphans: label files of a YOLO folder that have no image next to them (the images are elsewhere).
        polygons: lines of a YOLO folder that are polygons (a YOLO-seg label file), read or not.
        unreadable: the label files of a YOLO folder that are not text or too large (name relative to the
            folder); their images are imported with no box, counted as refused (``box_unreadable``).
        unlisted_boxes: annotations of a COCO file that name an image the file does not list (left out).
        background: images of a YOLO folder with no label file: background images, imported with no box.
        unlabeled: images the ``manifest.json`` of an export of this app lists with no label, imported with
            none (``export_marks.py``).
    """

    format: str
    images: list[ImageBoxes]
    names: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    unlisted: int = 0
    names_file: str | None = None
    ambiguous: list[str] = field(default_factory=list)
    orphans: int = 0
    polygons: int = 0
    unreadable: list[str] = field(default_factory=list)
    unlisted_boxes: int = 0
    background: int = 0
    unlabeled: int = 0

    @property
    def flags(self) -> dict[str, int]:
        """Count the boxes read with each flag on.

        Returns:
            The number of boxes by flag (``occluded``, ``truncated``, ``difficult``), only for those on
            somewhere, in that order.
        """
        found: Counter[str] = Counter(
            flag for image in self.images for box in image.boxes for flag in box.flags
        )
        return {name: found[name] for name in FLAGS if found[name]}


def read_flags(*sources: Mapping[str, Any] | None) -> frozenset[str]:
    """Read the flags a box says it has, from the mappings that may hold them.

    A flag is on for ``true``, ``1``, ``"1"``, ``"true"`` or ``"yes"`` (any case); anything else is off.

    Args:
        sources: mappings with the keys ``occluded``, ``truncated`` and ``difficult`` (a COCO annotation, its
            ``attributes``, the ``flags`` of a LabelMe shape...); None is skipped.

    Returns:
        The flags that are on in any of them.
    """
    return frozenset(name for source in sources if source for name in FLAGS if _is_on(source.get(name)))


def _is_on(value: object) -> bool:
    """Tell whether a value from a file says "yes".

    Args:
        value: any JSON or XML value.

    Returns:
        True for ``true``, 1, ``"1"``, ``"true"`` and ``"yes"`` (any case).
    """
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes"}
    return isinstance(value, bool | int | float) and value == 1


def image_size(path: Path) -> Size | None:
    """Read the size of an image as the app shows it (the header only).

    Args:
        path: the image file.

    Returns:
        ``(width, height)``, or None when the file is not an image the app supports.
    """
    try:
        info = read_image(path)
    except AppError:
        return None
    return info.width, info.height


def relative_box(
    x: float, y: float, width: float, height: float, size: Size
) -> tuple[float, float, float, float]:
    """Turn a box in pixels into a box relative to the image.

    Args:
        x: left edge in pixels.
        y: top edge in pixels.
        width: width in pixels.
        height: height in pixels.
        size: the size of the image in pixels.

    Returns:
        ``(x, y, width, height)`` as fractions of the image (not clamped).
    """
    return x / size[0], y / size[1], width / size[0], height / size[1]


def annotation_roots(path: Path, images_folder: Path | None) -> list[Path]:
    """List the folders the images of an annotation file are looked for in.

    The folder given by the person comes first, then the folder of the file, then an ``images`` folder next
    to the folder of the file (the layout with ``annotations/`` and ``images/`` side by side).

    Args:
        path: the annotation file.
        images_folder: the folder of the images when they are not next to the file, or None.

    Returns:
        The folders, in order of preference.
    """
    roots = [*([images_folder] if images_folder is not None else []), path.parent]
    sibling = path.parent.parent / "images"
    if sibling.is_dir():
        roots.append(sibling)
    return roots


class ImageIndex:
    """Finds the file of an image an annotation file names, under the folders it may be in.

    A name is tried as a path under each root, then under ``images`` of each root, and last by its file name
    alone when exactly one image under the roots has it (the folders of a dataset are often reorganised).

    Attributes:
        roots: the folders to look in, in order of preference.
    """

    def __init__(self, roots: Iterable[Path]) -> None:
        self.roots = list(dict.fromkeys(roots))
        self._by_name: dict[str, list[Path]] | None = None
        self._names: dict[Path, frozenset[str]] = {}

    def find(self, name: str) -> Path | None:
        r"""Find the file of an image; it is never looked for outside the roots.

        Args:
            name: the name as the annotation file gives it (``a.jpg`` or ``sub/a.jpg``; ``\`` counts as
                ``/``). An absolute path, one with ``..`` or one with a ``:`` in any part (a drive, as in
                ``D:a.jpg`` or ``sub/D:a.jpg``, which Windows reads from the current folder of that drive,
                or a stream) is only matched by its file name.

        Returns:
            The file, or None when none (or more than one, by file name alone) matches.
        """
        parts = [part for part in name.replace("\\", "/").split("/") if part not in ("", ".")]
        if not parts:
            return None
        if not Path(name).is_absolute() and ".." not in parts and ":" not in name:
            for root in self.roots:
                for base in (root, root / "images"):
                    target = base.joinpath(*parts)
                    if self._exact(target):
                        return target
        return self._unique(PureWindowsPath(parts[-1]).name)

    def is_ambiguous(self, name: str) -> bool:
        """Tell whether a name found no file only because more than one file has its file name.

        Args:
            name: the name as the annotation file gives it.

        Returns:
            True when ``find`` gave None because several files under the roots share the file name.
        """
        parts = [part for part in name.replace("\\", "/").split("/") if part not in ("", ".")]
        if not parts or self.find(name) is not None:
            return False
        return len(self._matches(PureWindowsPath(parts[-1]).name)) > 1

    def _exact(self, target: Path) -> bool:
        """Tell whether a file exists under exactly the name it is given, case included.

        On a case-insensitive disk ``ROOT.JPG`` is a file too, so the names of each folder are read once (and
        kept) to compare the name with the one on disk.

        Args:
            target: the path of the file.

        Returns:
            True when the target is a file and its name is one of the names in its folder, else False.
        """
        if not target.is_file():
            return False
        parent = target.parent
        names = self._names.get(parent)
        if names is None:
            try:
                names = frozenset(entry.name for entry in parent.iterdir())
            except OSError:
                names = frozenset()
            self._names[parent] = names
        return target.name in names

    def _unique(self, file_name: str) -> Path | None:
        """Find the one image under the roots with a file name.

        Args:
            file_name: the file name.

        Returns:
            The file when exactly one has the name (ignoring case), else None.
        """
        matches = self._matches(file_name)
        return matches[0] if len(matches) == 1 else None

    def _matches(self, file_name: str) -> list[Path]:
        """List the images under the roots that have a file name.

        Args:
            file_name: the file name.

        Returns:
            The files (each once, ignoring case in the name).
        """
        return list(dict.fromkeys(self._images().get(file_name.lower(), [])))

    def _images(self) -> dict[str, list[Path]]:
        """List every image under the roots by lower-case file name (read once).

        Returns:
            The files of each name.
        """
        if self._by_name is None:
            found: dict[str, list[Path]] = {}
            for root in self.roots:
                for folder, subfolders, files in walk_folder(root):
                    subfolders[:] = [name for name in subfolders if not name.startswith(".")]
                    for name in files:
                        if Path(name).suffix.lower() in EXTENSIONS and not name.startswith("._"):
                            found.setdefault(name.lower(), []).append(Path(folder) / name)
            self._by_name = found
        return self._by_name

    def count_unused(self, used: Iterable[Path]) -> int:
        """Count the images under the roots that are not among the ones used.

        Args:
            used: the files the annotation file named.

        Returns:
            How many distinct images under the roots are not in ``used``.
        """
        taken = {os.path.normcase(path) for path in used}
        every = {os.path.normcase(path) for paths in self._images().values() for path in paths}
        return len(every - taken)


def corner_box(
    corners: Sequence[str | None], size: Size, name: str, flags: frozenset[str] = frozenset()
) -> RawBox | str:
    """Turn the corners of a box in pixels, as an XML file writes them, into a box.

    Args:
        corners: left, top, right and bottom, as written (None when missing).
        size: the size of the image in pixels.
        name: the class name.
        flags: the flags the source says are on.

    Returns:
        The box, or ``box_invalid`` when a corner is missing or not a finite number.
    """
    try:
        left, top, right, bottom = (float(value or "") for value in corners)
    except ValueError:
        return INVALID
    if not all(math.isfinite(value) for value in (left, top, right, bottom)):
        return INVALID
    return RawBox(name, relative_box(left, top, right - left, bottom - top, size), flags)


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
