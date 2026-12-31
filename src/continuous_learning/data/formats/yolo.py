"""The YOLO format: one ``.txt`` per image with relative values, read and written.

It holds boxes (``class cx cy w h``) and polygons (YOLO-seg, ``class x1 y1 x2 y2 ...``).

**Reading** (``scan_yolo`` and ``scan_yolo_shapes``). The folder is walked for images. The label file of an
image is the ``.txt`` with the same name next to it, or in the ``labels`` folder that mirrors the ``images``
folder (the layout of Ultralytics and of this app's export); choosing the ``images`` folder or one of its
parts (``images/train``) works too, and so does choosing the ``labels`` folder or one of its parts
(``labels/train``): the images are then read from the ``images`` folder that mirrors it.
An image with no label file is a background image, as in YOLO: it is imported with no object, like one
whose label file is empty (``background``); only a folder with no label file at all leaves its images out
(``unlisted``). The class names come from ``classes.txt`` or ``obj.names`` (one name per line) or from the
``names`` of a ``data.yaml`` or ``dataset.yaml``, looked for in the folder, its ``labels`` folder, its
parent and, for a part of the ``images`` or ``labels`` folder, the dataset folder; without any, a class is
named by its number, and when names are known a class number past them is refused (``box_category_unknown``).

For boxes, a line has five numbers or six when a confidence follows; more numbers is a polygon, refused as
``box_shape`` or read as the box around it when the import asked for that (``polygons_as_boxes``); anything
else is ``box_invalid``. A label file that is not text (or is too large) is not an error of the folder: its
image is imported with no box, counted as refused (``box_unreadable``) and named in ``BoxScan.unreadable``.
For polygons, a line is a class number and at least 3 points from 0 to 1; a line of five or six numbers is a
box (``shape_kind``) and any other line is refused (``shape_invalid``). Unlike a box, a polygon whose class
number is past the names is kept, its class named by the number. A label file that is not text (or is too
large) is named in ``ShapeScan.unreadable`` and its image is imported with no shape, counted as refused
(``shape_invalid``). The lines keep their order, the order of the objects of each image.

**Writing** (``yolo_boxes_label``, ``yolo_shapes_label``, ``yolo_classes`` and the ``data.yaml``): the
layout and the rules of an export are told in ``boxes.py`` and ``shapes.py``. The number of a class is the
number it had in the YOLO dataset it was imported from with a names file (``ProjectClass.source_number``), so
a round trip keeps the numbers and the gaps take the names of that file; a class added later comes after
them. Without such numbers, it is the number its name has when every class is named by a whole number (a
dataset read without a names file), the gaps named by their own number; otherwise it is the position among
the classes (``yolo_numbers``, ``keeps_numbers``).
"""

import math
import os
import re
from collections.abc import Sequence
from pathlib import Path

from continuous_learning.core.errors_data import BoxFileNotReadable
from continuous_learning.core.folder_walk import walk_folder
from continuous_learning.data.formats.box_scan import (
    IMAGE_FILE_MAX,
    INVALID,
    SHAPE,
    UNKNOWN_CATEGORY,
    UNREADABLE,
    BoxScan,
    ImageBoxes,
    RawBox,
    image_size,
)
from continuous_learning.data.formats.boxes import RELATIVE_DIGITS, YOLO, BoxImage, number
from continuous_learning.data.formats.shape_scan import (
    RINGS,
    SHAPE_INVALID,
    SHAPE_KIND,
    ImageShapes,
    RawShape,
    ShapeScan,
    relative_ring,
)
from continuous_learning.data.formats.shapes import ShapeImage, ShapeItem, outlines
from continuous_learning.projects.image_records import EXTENSIONS, Candidate
from continuous_learning.projects.project_models import ProjectClass

NAMES_FILES: tuple[str, ...] = ("classes.txt", "obj.names", "data.yaml", "dataset.yaml", "data.yml")

NOT_LABELS: frozenset[str] = frozenset({"readme", "license", "licence", "notes", "changelog"})

LABELS = "labels"

IMAGES = "images"

BOX_VALUES = 5  # class cx cy w h

WITH_CONFIDENCE = 6

MIN_POLYGON_VALUES = 6  # three points, x and y of each

SOURCE_NUMBER = re.compile(r"0|[1-9]\d{0,5}")  # a class named by its YOLO number

KEY_LINE = re.compile(r"^names\s*:\s*(.*)$")

ITEM_LINE = re.compile(r"^\s+(?:-\s*(?P<item>.+)|(?P<index>\d+)\s*:\s*(?P<name>.+))$")


def _unquote(text: str) -> str:
    """Remove the quotes and a trailing comment from a YAML scalar.

    Args:
        text: the scalar as written.

    Returns:
        The text without quotes.
    """
    text = text.strip()
    if text[:1] in ("'", '"') and text.find(text[0], 1) > 0:
        return text[1 : text.find(text[0], 1)]
    return text.split(" #")[0].strip()


def _inline_items(body: str) -> list[str]:
    """Split the inside of an inline YAML list or map at its commas, keeping the commas inside quotes.

    Args:
        body: the text between the brackets or the braces.

    Returns:
        The items as written (quotes kept), without the empty ones.
    """
    parts: list[str] = []
    current: list[str] = []
    quote = ""
    for char in body:
        if quote:
            quote = "" if char == quote else quote
        elif char in "'\"":
            quote = char
        elif char == ",":
            parts.append("".join(current))
            current = []
            continue
        current.append(char)
    parts.append("".join(current))
    return [part for part in parts if part.strip()]


def _inline_map(body: str) -> list[str] | None:
    """Read an inline YAML map of class number to name (``{0: Crack, 2: Blow}``).

    Args:
        body: the text between the braces.

    Returns:
        The names ordered by class number (a gap is named by its number), or None when an item is not
        ``number: name``.
    """
    found: dict[int, str] = {}
    for item in _inline_items(body):
        key, colon, name = item.partition(":")
        if not colon or not key.strip().isdecimal():
            return None
        found[int(key)] = _unquote(name)
    if not found:
        return None
    return [found.get(number, str(number)) for number in range(max(found) + 1)]


def parse_yaml_names(text: str) -> list[str] | None:
    """Read the ``names`` of a YOLO ``data.yaml`` (a list or a map of number to name; nothing else is read).

    Both may be written inline (``[a, 'b, c']``, ``{0: a, 1: b}``) or one item per line.

    Args:
        text: the content of the file.

    Returns:
        The names ordered by class number (a gap is named by its number), or None when the file has none.
    """
    lines = text.splitlines()
    for position, line in enumerate(lines):
        match = KEY_LINE.match(line)
        if match is None:
            continue
        inline = match.group(1).strip()
        if inline.startswith("["):
            body = inline.strip("[]")
            return [_unquote(part) for part in _inline_items(body)] or None
        if inline.startswith("{"):
            return _inline_map(inline.strip("{}"))
        found: dict[int, str] = {}
        sequence: list[str] = []
        for after in lines[position + 1 :]:
            item = ITEM_LINE.match(after)
            if item is None:
                if after.strip() and not after.lstrip().startswith("#"):
                    break
                continue
            if item.group("item") is not None:
                sequence.append(_unquote(item.group("item")))
            else:
                found[int(item.group("index"))] = _unquote(item.group("name"))
        if sequence:
            return sequence
        if found:
            return [found.get(number, str(number)) for number in range(max(found) + 1)]
        return None
    return None


def read_names(folders: list[Path]) -> tuple[list[str], str | None]:
    """Find the class names of a YOLO dataset.

    Args:
        folders: where to look, in order of preference.

    Returns:
        The names (empty when no file gives any) and the file they came from.
    """
    for folder in folders:
        for file_name in NAMES_FILES:
            file = folder / file_name
            if not file.is_file():
                continue
            try:
                text = file.read_text(encoding="utf-8-sig")
            except (OSError, ValueError):
                continue
            if file.suffix in (".yaml", ".yml"):
                names = parse_yaml_names(text)
            else:
                names = [line.strip() for line in text.splitlines() if line.strip()]
            if names:
                return names, str(file)
    return [], None


def yolo_label_candidates(image: Path, root: Path) -> list[Path]:
    """Give where the label file of an image may be.

    Args:
        image: the image file under ``root``.
        root: the folder the person chose.

    Returns:
        The ``.txt`` next to the image and the one in the mirrored ``labels`` folder (when the image is under
        an ``images`` folder: inside ``root``, ``root`` itself or one that holds it, as ``images/train``), in
        that order.
    """
    found = [image.with_suffix(".txt")]
    parts = image.parts
    inside = [number for number, part in enumerate(parts[:-1]) if part.lower() == IMAGES]
    if inside:
        at = inside[-1]
        found.append(Path(*parts[:at], LABELS, *parts[at + 1 :]).with_suffix(".txt"))
    return found


def read_lines(file: Path) -> list[str]:
    """Read the non-empty lines of a label file.

    Args:
        file: the label file.

    Returns:
        The lines, stripped.

    Raises:
        BoxFileNotReadable: if the file is too large or not text.
    """
    try:
        if file.stat().st_size > IMAGE_FILE_MAX:
            raise BoxFileNotReadable(str(file))
        text = file.read_text(encoding="utf-8-sig")
    except (OSError, ValueError) as error:
        raise BoxFileNotReadable(str(file)) from error
    return [line.strip() for line in text.splitlines() if line.strip()]


def polygon_box(tokens: Sequence[str], names: Sequence[str]) -> RawBox | str:
    """Read the box around a polygon: the smallest one that holds all of its points.

    Args:
        tokens: ``class x1 y1 x2 y2 ...``, all relative, as a YOLO-seg label file writes it.
        names: the class names by number.

    Returns:
        The box around the polygon, or ``box_invalid`` when the line is not a polygon of three points or more,
        or holds a value that is not a finite number.
    """
    points = tokens[1:]
    if not tokens[0].isdecimal() or len(points) < MIN_POLYGON_VALUES or len(points) % 2:
        return INVALID
    try:
        values = [float(item) for item in points]
    except ValueError:
        return INVALID
    if not all(math.isfinite(value) for value in values):
        return INVALID
    left, top = min(values[0::2]), min(values[1::2])
    class_number = int(tokens[0])
    if names and class_number >= len(names):
        return UNKNOWN_CATEGORY
    name = names[class_number] if class_number < len(names) else tokens[0]
    return RawBox(name, (left, top, max(values[0::2]) - left, max(values[1::2]) - top))


def parse_line(line: str, names: list[str], polygons_as_boxes: bool = False) -> RawBox | str:
    """Read one line of a label file.

    Args:
        line: ``class cx cy w h`` (and optionally a confidence).
        names: the class names by number.
        polygons_as_boxes: read a polygon (a YOLO-seg line) as the box around it instead of refusing it.

    Returns:
        The box, or the reason it was refused (``box_shape`` for a polygon that was not asked for,
        ``box_invalid`` otherwise).
    """
    tokens = line.split()
    if len(tokens) > WITH_CONFIDENCE:
        return polygon_box(tokens, names) if polygons_as_boxes else SHAPE
    if len(tokens) not in (BOX_VALUES, WITH_CONFIDENCE) or not tokens[0].isdecimal():
        return INVALID
    try:
        cx, cy, width, height = (float(token) for token in tokens[1:BOX_VALUES])
    except ValueError:
        return INVALID
    if not all(math.isfinite(value) for value in (cx, cy, width, height)):
        return INVALID
    class_number = int(tokens[0])
    if names and class_number >= len(names):
        return UNKNOWN_CATEGORY
    name = names[class_number] if class_number < len(names) else tokens[0]
    return RawBox(name, (cx - width / 2, cy - height / 2, width, height))


def yolo_folders(root: Path, images_folder: Path | None) -> tuple[Path, list[Path]]:
    """Tell where the images of a YOLO folder are and where its class names may be.

    Args:
        root: the folder the person chose.
        images_folder: the folder of the images the person chose apart, or None.

    Returns:
        The folder of the images: ``images_folder``; else, when ``root`` is or is inside a ``labels`` folder
        (``labels/train``), the ``images`` folder that mirrors it if it exists; else ``root``. Then the
        folders of the names: ``root``, its ``labels`` folder, its parent and, for a part of an ``images`` or
        ``labels`` folder (``images/train``), the dataset folder that holds it.
    """
    names = [root, root / LABELS, root.parent]
    inside = [number for number, part in enumerate(root.parts) if part.lower() in (IMAGES, LABELS)]
    if not inside:
        return images_folder or root, names
    at = inside[-1]
    dataset = Path(*root.parts[:at])
    names.append(dataset)
    if images_folder is not None or root.parts[at].lower() == IMAGES:
        return images_folder or root, names
    mirror = dataset.joinpath(IMAGES, *root.parts[at + 1 :])
    return (mirror, names) if mirror.is_dir() else (root, names)


def scan_yolo(root: Path, polygons_as_boxes: bool = False, images_folder: Path | None = None) -> BoxScan:
    """Read a YOLO folder: the images with their boxes (none for an image without a label file).

    Args:
        root: the folder (it holds the images and labels, or ``images`` and ``labels``), or the folder of the
            labels when ``images_folder`` is given.
        polygons_as_boxes: read a YOLO-seg polygon as the box around it (a detection project), instead of
            counting it as a refused shape; nothing else changes, a polygon of fewer than three points is
            still refused.
        images_folder: the folder of the images when they are not under ``root`` (the label files are found
            as ``yolo_label_paths`` says); None finds it as ``yolo_folders`` says.

    Returns:
        The scan, with the class names found and the file they came from.
    """
    images_root, name_folders = yolo_folders(root, images_folder)
    names, names_file = read_names(name_folders)
    items: list[ImageBoxes] = []
    polygons = 0
    unreadable: list[str] = []
    background: list[ImageBoxes] = []
    labels_seen = count_label_files(root, names_file)
    for folder, subfolders, files in walk_folder(images_root):
        subfolders[:] = sorted(name for name in subfolders if not name.startswith("."))
        for file_name in sorted(files):
            image = Path(folder) / file_name
            if file_name.startswith("._") or image.suffix.lower() not in EXTENSIONS:
                continue
            found = yolo_label_paths(image, root, images_root)
            label = next((item for item in found if item.is_file()), None)
            entry = ImageBoxes(Candidate(image, image.name, str(image.parent)))
            items.append(entry)
            if label is None:
                background.append(entry)
                continue
            try:
                lines = read_lines(label)
            except BoxFileNotReadable:
                unreadable.append(shown(label, root))
                entry.refused.append(UNREADABLE)
                continue
            for line in lines:
                polygons += len(line.split()) > WITH_CONFIDENCE
                made = parse_line(line, names, polygons_as_boxes)
                if isinstance(made, str):
                    entry.refused.append(made)
                else:
                    entry.boxes.append(made)
    orphans = max(0, labels_seen - len(items) + len(background))
    if len(items) == len(background):  # no image has a label file: not a YOLO folder, nothing is background
        return BoxScan(YOLO, [], names, [], len(background), names_file, orphans=orphans, polygons=polygons)
    return BoxScan(
        YOLO,
        items,
        names,
        [],
        0,
        names_file,
        orphans=orphans,
        polygons=polygons,
        unreadable=unreadable,
        background=len(background),
    )


def shown(label: Path, root: Path) -> str:
    """Give the path of a label file as the preview lists it: from the folder chosen when it is inside.

    Args:
        label: the label file.
        root: the folder chosen.

    Returns:
        The relative path with ``/``, or the full path of a file outside ``root``.
    """
    return label.relative_to(root).as_posix() if label.is_relative_to(root) else label.as_posix()


def parse_seg_line(line: str, names: list[str], position: int) -> RawShape | str:
    """Read one line of a YOLO-seg label file.

    Args:
        line: ``class x1 y1 x2 y2 ...`` relative to the image.
        names: the class names by number.
        position: the place of the line in the file.

    Returns:
        The polygon, or the reason it was refused (``shape_kind`` for a box, ``shape_invalid`` otherwise).
    """
    tokens = line.split()
    if len(tokens) in (BOX_VALUES, WITH_CONFIDENCE) and tokens[0].isdecimal():
        return SHAPE_KIND
    if not tokens or not tokens[0].isdecimal():
        return SHAPE_INVALID
    try:
        numbers = [float(token) for token in tokens[1:]]
    except ValueError:
        return SHAPE_INVALID
    ring = relative_ring(numbers, (1, 1))
    if ring is None:
        return SHAPE_INVALID
    class_number = int(tokens[0])
    name = names[class_number] if class_number < len(names) else tokens[0]
    return RawShape(name, RINGS, (ring,), (float(position),))


def yolo_label_paths(image: Path, root: Path, images_root: Path) -> list[Path]:
    """Give where the YOLO or YOLO-seg label file of an image may be.

    Args:
        image: the image file under ``images_root``.
        root: the folder of the labels the person chose.
        images_root: the folder of the images (``root`` when they are together).

    Returns:
        The places of ``yolo_label_candidates``, then, when the images are in another folder, the ``.txt`` at
        the same place under ``root`` and the one of the same name right in ``root``.
    """
    found = yolo_label_candidates(image, images_root)
    if images_root != root:
        found += [root / image.relative_to(images_root).with_suffix(".txt"), root / f"{image.stem}.txt"]
    return found


def is_label_name(name: str) -> bool:
    """Tell whether a file name can be a YOLO label file.

    Args:
        name: the file name.

    Returns:
        True for a ``.txt`` file that is not a README, LICENSE or the like (``README.roboflow.txt`` too: the
        part of the name before its first dot is read).
    """
    stem, suffix = os.path.splitext(name.lower())
    return suffix == ".txt" and stem.split(".")[0] not in NOT_LABELS


def count_label_files(root: Path, names_file: str | None) -> int:
    """Count the ``.txt`` label files of a folder.

    The file of the class names, a README or a LICENSE is left out.

    Args:
        root: the folder.
        names_file: the file of the class names, if any.

    Returns:
        How many label files it holds, in its subfolders too.
    """
    names = names_file and Path(names_file).name
    count = 0
    for _, subfolders, files in walk_folder(root):
        subfolders[:] = [name for name in subfolders if not name.startswith(".")]
        count += sum(1 for name in files if is_label_name(name) and name != names)
    return count


def scan_yolo_shapes(root: Path, images_folder: Path | None = None) -> ShapeScan:
    """Read a YOLO-seg folder: the images with their polygons (none for an image without a label file).

    Args:
        root: the folder (it holds the images and labels, or ``images`` and ``labels``), or the folder of the
            labels when ``images_folder`` is given.
        images_folder: the folder of the images when they are not under ``root``; None finds it as
            ``yolo_folders`` says.

    Returns:
        The scan, with the class names found and the file they came from.
    """
    images_root, name_folders = yolo_folders(root, images_folder)
    names, names_file = read_names(name_folders)
    items: list[ImageShapes] = []
    unlisted = 0
    background: list[ImageShapes] = []
    unreadable: list[str] = []
    labels_seen = count_label_files(root, names_file)
    for folder, subfolders, files in walk_folder(images_root):
        subfolders[:] = sorted(name for name in subfolders if not name.startswith("."))
        for file_name in sorted(files):
            image = Path(folder) / file_name
            if file_name.startswith("._") or image.suffix.lower() not in EXTENSIONS:
                continue
            found = yolo_label_paths(image, root, images_root)
            label = next((item for item in found if item.is_file()), None)
            size = image_size(image)
            if size is None:
                unlisted += 1
                continue
            entry = ImageShapes(Candidate(image, image.name, str(image.parent)), size)
            items.append(entry)
            if label is None:
                background.append(entry)
                continue
            try:
                lines = read_lines(label)
            except BoxFileNotReadable:
                unreadable.append(label.relative_to(root).as_posix())
                entry.refused.append(SHAPE_INVALID)
                continue
            for position, line in enumerate(lines):
                made = parse_seg_line(line, names, position)
                if isinstance(made, str):
                    entry.refused.append(made)
                else:
                    entry.shapes.append(made)
    orphans = max(0, labels_seen - len(items) + len(background))
    if len(items) == len(background):  # no image has a label file: not a YOLO folder, nothing is background
        return ShapeScan(YOLO, [], names, [], unlisted + len(background), names_file, orphans=orphans)
    return ShapeScan(
        YOLO,
        items,
        names,
        [],
        unlisted,
        names_file,
        orphans=orphans,
        unreadable=unreadable,
        background=len(background),
    )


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


def renumber(position: int, numbers: Sequence[int] | None) -> int:
    """Give the YOLO number of the class at a position.

    Args:
        position: the position among the classes of the annotation type.
        numbers: the YOLO number of each class by position, or None for the position itself.

    Returns:
        The number.
    """
    return position if numbers is None else numbers[position]


def numbered_by_source(classes: Sequence[ProjectClass]) -> bool:
    """Tell whether every class is named by a distinct whole number, as a dataset read without names is.

    Args:
        classes: the classes of the annotation type.

    Returns:
        True when there is a class and each name is a plain whole number (no sign, no leading zero) used once.
    """
    names = [item.name for item in classes]
    return (
        bool(names) and len(set(names)) == len(names) and all(SOURCE_NUMBER.fullmatch(name) for name in names)
    )


def has_source_numbers(classes: Sequence[ProjectClass]) -> bool:
    """Tell whether a class came from a YOLO dataset with a names file and keeps its number there.

    Args:
        classes: the classes of the annotation type.

    Returns:
        True when a class has a ``source_number``.
    """
    return any(item.source_number is not None for item in classes)


def keeps_numbers(classes: Sequence[ProjectClass]) -> bool:
    """Tell whether a YOLO export writes the numbers of the source dataset instead of the positions.

    Args:
        classes: the classes of the annotation type.

    Returns:
        True when a class has a source number or every class is named by a whole number.
    """
    return has_source_numbers(classes) or numbered_by_source(classes)


def source_numbers(classes: Sequence[ProjectClass], names: Sequence[str]) -> list[int]:
    """Give the YOLO number of each class of an annotation type imported from a YOLO dataset.

    Args:
        classes: the classes of the annotation type.
        names: the class names of that dataset, by number.

    Returns:
        By position, the source number of the class; a class without one (or with a number an earlier class
        has) gets the next number after the names and the source numbers, in order.
    """
    taken: set[int] = set()
    kept: list[int | None] = []
    for item in classes:
        number = item.source_number
        kept.append(None if number is None or number in taken else number)
        if number is not None:
            taken.add(number)
    free = max(len(names), max(taken, default=-1) + 1)
    numbers = []
    for number in kept:
        if number is None:
            number, free = free, free + 1
        numbers.append(number)
    return numbers


def yolo_numbers(classes: Sequence[ProjectClass], names: Sequence[str] = ()) -> list[int]:
    """Give the YOLO number of each class.

    Args:
        classes: the classes of the annotation type.
        names: the class names of the YOLO dataset they were imported from, by number
            (``Project.source_names_of``).

    Returns:
        By position, the source number (``source_numbers``) when a class has one; else the number its name
        gives when every class is named by a whole number (``numbered_by_source``); else its position from 0.
    """
    if has_source_numbers(classes):
        return source_numbers(classes, names)
    if numbered_by_source(classes):
        return [int(item.name) for item in classes]
    return list(range(len(classes)))


def numbered_names(classes: Sequence[ProjectClass], names: Sequence[str] = ()) -> list[str]:
    """Give the class names by YOLO number, from 0 to the highest.

    Args:
        classes: the classes of the annotation type.
        names: the class names of the YOLO dataset they were imported from, by number.

    Returns:
        The name at each number, up to the last name of the dataset when the classes keep its numbers; a
        number no class has then takes the name of the dataset, else it is named by itself.
    """
    gaps = names if has_source_numbers(classes) else ()
    numbers = yolo_numbers(classes, names)
    by_number = {number: item.name for number, item in zip(numbers, classes, strict=True)}
    last = max(max(by_number, default=-1) + 1, len(gaps))
    return [
        by_number.get(position, gaps[position] if position < len(gaps) else str(position))
        for position in range(last)
    ]


def yolo_boxes_label(image: BoxImage, numbers: Sequence[int] | None = None) -> str | None:
    """Build the label file of an image.

    Args:
        image: the image.
        numbers: the YOLO number of each class by position (``yolo_numbers``); the position itself when None.

    Returns:
        The text (one line per box, empty for an image marked complete with no box), or None when the image
        has no label file: nobody labelled it, or its label says nothing a YOLO file can say.
    """
    if image.boxes:
        return "".join(
            f"{yolo_line(renumber(class_number, numbers), bbox)}\n" for class_number, bbox in image.boxes
        )
    return "" if image.complete else None


def yolo_classes(classes: Sequence[ProjectClass], names: Sequence[str] = ()) -> str:
    """Build ``classes.txt``.

    Args:
        classes: the classes of the annotation type.
        names: the class names of the YOLO dataset they were imported from, by number.

    Returns:
        One name per line, by YOLO number (``numbered_names``).
    """
    return "".join(f"{name}\n" for name in numbered_names(classes, names))


def yaml_text(value: str) -> str:
    r"""Quote a text for a YAML double-quoted scalar.

    Args:
        value: the text.

    Returns:
        The text in double quotes with ``\\`` and ``"`` escaped.
    """
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def yolo_yaml(classes: Sequence[ProjectClass], source: Sequence[str] = ()) -> str:
    """Build ``data.yaml`` (the dataset file Ultralytics-style tools read).

    Args:
        classes: the classes of the annotation type.
        source: the class names of the YOLO dataset they were imported from, by number.

    Returns:
        The YAML: the folder (``.``), ``train`` and ``val`` (both ``images``, the export is not split) and
        ``names`` as a map of number to name.
    """
    names = "".join(
        f"  {position}: {yaml_text(name)}\n" for position, name in enumerate(numbered_names(classes, source))
    )
    return f"path: .\ntrain: images\nval: images\nnames:\n{names}"


def yolo_split_yaml(classes: Sequence[ProjectClass], parts: Sequence[str], source: Sequence[str] = ()) -> str:
    """Build the ``data.yaml`` of a training set split into parts (``<part>/images`` and ``<part>/labels``).

    Args:
        classes: the classes of the annotation type.
        parts: the parts that have images (``train``, ``val``, ``test``), in that order.
        source: the class names of the YOLO dataset they were imported from, by number.

    Returns:
        The YAML: the folder (``.``), ``<part>: <part>/images`` for each part and ``names`` as a map of number
        to name (the trainer finds the labels by replacing ``images`` with ``labels`` in each path).
    """
    names = "".join(
        f"  {position}: {yaml_text(name)}\n" for position, name in enumerate(numbered_names(classes, source))
    )
    folders = "".join(f"{part}: {part}/images\n" for part in parts)
    return f"path: .\n{folders}names:\n{names}"


def yolo_lines(item: ShapeItem, width: int, height: int, numbers: Sequence[int] | None = None) -> list[str]:
    """Write the lines of a YOLO-seg label for one shape.

    Args:
        item: the polygon or mask.
        width: the width of the image in pixels.
        height: the height of the image in pixels.
        numbers: the YOLO number of each class by position (``yolo_numbers``); the position itself when None.

    Returns:
        One line ``class x1 y1 ...`` per polygon: one for a polygon, one per part for a mask (traced with
        ``mask_to_polygons`` without simplifying, so the lines hold the edges of the pixels).

    Raises:
        DamagedFile: if the file of a mask cannot be read.
    """
    lines = []
    for ring in outlines(item, width, height):
        values = (number(value, RELATIVE_DIGITS) for point in ring for value in point)
        lines.append(" ".join([str(renumber(item.class_number, numbers)), *values]))
    return lines


def yolo_shapes_label(image: ShapeImage, numbers: Sequence[int] | None = None) -> str | None:
    """Build the label file of an image.

    Args:
        image: the image.
        numbers: the YOLO number of each class by position (``yolo_numbers``); the position itself when None.

    Returns:
        The text (one line per polygon, empty for an image marked complete with no shape), or None when the
        image has no label file: nobody labelled it, or its label says nothing a YOLO file can say.

    Raises:
        DamagedFile: if the file of a mask cannot be read.
    """
    if image.shapes:
        return "".join(
            f"{line}\n"
            for item in image.shapes
            for line in yolo_lines(item, image.width, image.height, numbers)
        )
    return "" if image.complete else None
