"""The mask PNG format: a folder of images with their mask files, a class per pixel value, read and written.

**Reading** (``scan_mask_folder``).

The masks are paired with the images as an import of images pairs them (``data.masks``: the same name with
another extension, a ``_mask`` or ``_gt`` ending, or a parallel ``masks`` folder; then checked by content and
size). Each pixel value other than 0 is a region: a palette index, a grey level (a 0/255 mask has the single
value 255) or, in colour, ``r<<16 | g<<8 | b``. The value is named by the class names of the folder
(``classes.txt``, ``obj.names`` or the ``names`` of a ``data.yaml``, value 0 first, so a value names the
class at its position) and otherwise by its number; the person maps each name to a class in the preview, as
for the other formats, and a value the names file does not have is shown as unknown.

0 is the background. An image with no mask file is not imported (``unlisted``); one whose mask has only 0 is
imported with no shape. One mask file holds one class per pixel, so its regions never overlap. A folder of
0/255 masks whose edges were smoothed by a resize (``is_smoothed``) is read as 0/255: the pixels from 128 on
are the region of 255.

Two more layouts are read (the ones the export writes, ``data.shape_formats``):

- **Instance ids.** When the folder has an ``instances.json`` (``{"masks/a.png": [{"id": 1, "class":
  "Cell"}]}``, the path from the folder), the mask files it lists hold the id of an object in each pixel:
  every id is one object named by its class, its parts kept together (an object split by a later one
  over it stays one object), and the file is trusted without the content check that tells a
  mask from a photo (a mask with many ids is not a few-valued mask).
- **One binary mask per class.** A file ``masks/<class>/<image>.png`` (or ``masks/<image>_<class>.png``) next
  to the image in ``images/`` (the folders of ``data.masks``) is the region of that class: the union of its
  pixels other than 0. An image can have one file per class; the folder name (or the ending) names the
  class.

**Writing** (``class_png``, ``instance_png``, ``instances_text``, ``binary_pngs`` and ``classes_text``): the
layout and the rules of an export are told in ``shapes.py``.
"""

import io
import json
from collections.abc import Sequence
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image

from continuous_learning.core.errors_labels import ShapeInvalid
from continuous_learning.core.folder_walk import walk_folder
from continuous_learning.data.formats.box_scan import image_size
from continuous_learning.data.formats.shape_scan import (
    INSTANCE,
    MASKS,
    SHAPE_INVALID,
    VALUES,
    ImageShapes,
    RawShape,
    ShapeScan,
    mask_values,
)
from continuous_learning.data.formats.shapes import (
    BACKGROUND,
    BYTE_MAX,
    MASKS_FOLDER,
    ON,
    WORD_MAX,
    ShapeImage,
    shape_mask,
)
from continuous_learning.data.formats.yolo import read_names
from continuous_learning.data.media.masks import (
    IMAGE_FOLDERS,
    MASK_EXTENSIONS,
    MASK_FOLDERS,
    MAX_VALUES,
    Pairs,
    confirm_pairs,
    find_pairs,
)
from continuous_learning.labeling.shapes.shapes import class_map
from continuous_learning.projects.image_records import EXTENSIONS, Candidate
from continuous_learning.projects.project_models import ProjectClass

SMOOTHED = 255  # the value a smoothed 0/255 mask is read as

SMOOTHED_SPLIT = 128  # its pixels from this value on are the region

INSTANCES_FILE = "instances.json"

INSTANCES_MAX = 5_000_000  # bytes of ``instances.json`` that are read

SUFFIX_NOT_CLASS = frozenset({"mask", "gt"})  # endings of a mask of the image itself, not of a class


def _files(root: Path) -> list[Path]:
    """List the images and candidate masks under a folder.

    Args:
        root: the folder.

    Returns:
        The files, folder by folder in name order (hidden folders and ``._`` files left out).
    """
    found: list[Path] = []
    wanted = set(EXTENSIONS) | MASK_EXTENSIONS
    for folder, subfolders, files in walk_folder(root):
        subfolders[:] = sorted(name for name in subfolders if not name.startswith("."))
        for name in sorted(files):
            if not name.startswith("._") and Path(name).suffix.lower() in wanted:
                found.append(Path(folder) / name)
    return found


def mask_counts(path: Path) -> dict[int, int]:
    """Count the pixels of each value of a mask file.

    Args:
        path: the mask file.

    Returns:
        The number of pixels by value, smallest value first.

    Raises:
        OSError: if the file cannot be read.
        ValueError: if it is not an image, or its channels are not grey or 8-bit colour.
    """
    values, counts = np.unique(mask_values(path), return_counts=True)
    return {int(value): int(count) for value, count in zip(values.tolist(), counts.tolist(), strict=True)}


def is_smoothed(masks: list[dict[int, int]], names: list[str]) -> bool:
    """Tell whether the masks of a folder are 0/255 masks whose edges were smoothed by a resize.

    They are when the names file names at most one class, the folder has more values than a mask of classes
    has (``data.masks.MAX_VALUES``) and 255 is the value with the most pixels after 0.

    Args:
        masks: the pixel counts of each mask (``mask_counts``).
        names: the class names by value.

    Returns:
        Whether the masks are read as 0/255, the pixels from 128 on being the region of 255.
    """
    total: dict[int, int] = {}
    for counts in masks:
        for value, count in counts.items():
            if value:
                total[value] = total.get(value, 0) + count
    return (
        len(names) <= 2 and len(total) > MAX_VALUES and max(total, key=lambda value: total[value]) == SMOOTHED
    )


def value_shapes(path: Path, values: list[int], names: list[str], smoothed: bool = False) -> list[RawShape]:
    """Make the regions of a mask file: one shape per pixel value other than 0.

    Args:
        path: the mask file.
        values: the values it holds (``mask_counts``).
        names: the class names by value (``names[value]``); a value past the end is named by its number.
        smoothed: read it as a smoothed 0/255 mask (``is_smoothed``): one region, of 255, from 128 on.

    Returns:
        The shapes, smallest value first.
    """
    if smoothed:
        upper = tuple(value for value in values if value >= SMOOTHED_SPLIT)
        groups = {SMOOTHED: upper} if upper else {}
    else:
        groups = {value: (value,) for value in values if value}
    shapes: list[RawShape] = []
    for value, members in groups.items():
        name = names[value] if value < len(names) and names[value].strip() else str(value)
        shapes.append(RawShape(name, VALUES, (path, members), (float(value),)))
    return shapes


def read_instances(root: Path) -> dict[str, dict[int, str]]:
    """Read ``instances.json``: the class of each object id of each mask file.

    Args:
        root: the folder that holds it.

    Returns:
        For each mask file (its path from ``root``, with ``/``), the class name of each id; empty when
        there is no file or it is not what the export writes.
    """
    path = root / INSTANCES_FILE
    try:
        if not path.is_file() or path.stat().st_size > INSTANCES_MAX:
            return {}
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}
    table: dict[str, dict[int, str]] = {}
    if not isinstance(data, dict):
        return table
    for key, rows in data.items():
        if not isinstance(rows, list):
            continue
        found = {
            row["id"]: row["class"]
            for row in rows
            if isinstance(row, dict)
            and isinstance(row.get("id"), int)
            and not isinstance(row.get("id"), bool)
            and isinstance(row.get("class"), str)
            and row["class"].strip()
        }
        table[str(key)] = found
    return table


def instance_shapes(path: Path, counts: dict[int, int], classes: dict[int, str]) -> list[RawShape]:
    """Make the objects of an instance-id mask: one region per id that shows and has a class.

    Args:
        path: the mask file.
        counts: the pixels of each value of the file (``mask_counts``).
        classes: the class name of each id (``read_instances``).

    Returns:
        The shapes, smallest id first; the order of the ids is the order objects overlap in.
    """
    return [
        RawShape(classes[value], INSTANCE, (path, (value,)), (float(value),))
        for value in sorted(counts)
        if value and value in classes
    ]


def _under(
    files: list[Path], root: Path, taken: set[int]
) -> tuple[dict[int, list[tuple[int, str]]], set[int]]:
    """Pair the binary masks of one class with their image.

    Args:
        files: the images and candidate masks (``_files``).
        root: the folder.
        taken: the positions already used as masks of another layout.

    Returns:
        For each image position, ``(mask position, class name)`` of its class masks in file order, and the
        positions of the masks used.
    """
    images: dict[tuple[str, str], list[int]] = {}
    for place, path in enumerate(files):
        if place not in taken and path.suffix.lower() in EXTENSIONS:
            images.setdefault((str(path.parent).lower(), path.stem.lower()), []).append(place)
    found: dict[int, list[tuple[int, str]]] = {}
    used: set[int] = set()
    for place, path in enumerate(files):
        if place in taken or path.suffix.lower() not in MASK_EXTENSIONS:
            continue
        parts = path.relative_to(root).parts
        stem = path.stem.lower()
        choice: tuple[int, str] | None = None
        if len(parts) >= 3 and parts[-3].lower() in MASK_FOLDERS:  # masks/<class>/<image>.png
            base = root.joinpath(*parts[:-3])
            matches = [
                image
                for folder in (base, *(base / name for name in IMAGE_FOLDERS))
                for image in images.get((str(folder).lower(), stem), [])
            ]
            if len(matches) == 1:
                choice = (matches[0], parts[-2])
        elif len(parts) >= 2 and parts[-2].lower() in MASK_FOLDERS:  # masks/<image>_<class>.png
            base = root.joinpath(*parts[:-2])
            wanted = [
                (image_stem, image)
                for folder in (base, *(base / name for name in IMAGE_FOLDERS))
                for (where, image_stem), places in images.items()
                if where == str(folder).lower() and stem.startswith(f"{image_stem}_")
                for image in places
            ]
            if wanted:
                longest = max(len(item[0]) for item in wanted)
                best = [item for item in wanted if len(item[0]) == longest]
                name = path.stem[longest + 1 :]
                if len(best) == 1 and name.lower() not in SUFFIX_NOT_CLASS:
                    choice = (best[0][1], name)
        if choice is not None:
            found.setdefault(choice[0], []).append((place, choice[1]))
            used.add(place)
    return found, used


def _class_shapes(entry: ImageShapes, masks: list[tuple[Path, str]]) -> None:
    """Add the region of each binary class mask of an image.

    Args:
        entry: the image.
        masks: each mask file and the name of its class.
    """
    for order, (path, name) in enumerate(masks):
        try:
            values = [value for value in mask_counts(path) if value]
        except (OSError, ValueError, SyntaxError):
            entry.refused.append(SHAPE_INVALID)
            continue
        if values:
            entry.shapes.append(RawShape(name, VALUES, (path, tuple(values)), (float(order),)))


def scan_mask_folder(root: Path) -> ShapeScan:
    """Read a folder of images and mask files: the images that have a mask, with the regions of each value.

    Args:
        root: the folder.

    Returns:
        The scan; ``unlisted`` counts the images with no mask and ``orphans`` the masks that matched more than
        one image (not used).
    """
    names, names_file = read_names([root, *(root / folder for folder in sorted(MASK_FOLDERS)), root.parent])
    files = _files(root)
    named = find_pairs([(str(path.parent), path.name) for path in files])
    table = read_instances(root)
    pairs, _ = confirm_pairs(named, files)
    listed = {
        mask: image
        for mask, image in named.masks.items()
        if files[mask].relative_to(root).as_posix() in table
    }
    pairs = Pairs({**pairs.masks, **listed}, pairs.ambiguous - set(listed))
    by_image = pairs.of_image()
    masks = set(pairs.masks) | set(pairs.ambiguous)
    by_class, class_masks = _under(files, root, masks)
    masks |= class_masks
    found: list[tuple[ImageShapes, Path, dict[int, int]]] = []
    unlisted = 0
    for position, path in enumerate(files):
        if position in masks or path.suffix.lower() not in EXTENSIONS:
            continue
        size = image_size(path)
        if (position not in by_image and position not in by_class) or size is None:
            unlisted += 1
            continue
        entry = ImageShapes(Candidate(path, path.name, str(path.parent)), size)
        if position in by_class and position not in by_image:
            _class_shapes(entry, [(files[place], name) for place, name in by_class[position]])
            found.append((entry, path, {}))
            continue
        mask = files[by_image[position][0]]
        try:
            counts = mask_counts(mask)
        except (OSError, ValueError, SyntaxError):
            entry.refused.append(SHAPE_INVALID)
            counts = {}
        classes = table.get(mask.relative_to(root).as_posix())
        if classes is not None:
            entry.shapes.extend(instance_shapes(mask, counts, classes))
            found.append((entry, mask, {}))
            continue
        found.append((entry, mask, counts))
    smoothed = is_smoothed([counts for _, _, counts in found if counts], names)
    for entry, mask, counts in found:
        if counts:
            entry.shapes.extend(value_shapes(mask, list(counts), names, smoothed))
    items = [entry for entry, _, _ in found]
    return ShapeScan(MASKS, items, names, [], unlisted, names_file, orphans=len(pairs.ambiguous))


def classes_text(classes: Sequence[ProjectClass]) -> str:
    """Build ``classes.txt`` of a mask export: the background first, so line ``n`` names the value ``n``.

    Args:
        classes: the classes of the annotation type.

    Returns:
        ``background`` and then one name per line.
    """
    return "".join(f"{name}\n" for name in (BACKGROUND, *(item.name for item in classes)))


def _png(values: np.ndarray) -> bytes:
    """Write integers as a grey PNG, 8 bits when they fit and 16 otherwise.

    Args:
        values: ``(height, width)`` non-negative integers.

    Returns:
        The bytes of the file.
    """
    wide = int(values.max(initial=0)) > BYTE_MAX
    buffer = io.BytesIO()
    Image.fromarray(values.astype(np.uint16 if wide else np.uint8)).save(buffer, format="PNG", optimize=True)
    return buffer.getvalue()


def mask_stem(image: ShapeImage) -> str:
    """Give the stem the files of an image are named after.

    Args:
        image: the image.

    Returns:
        The stem of its file name.
    """
    return PurePosixPath(image.name).stem


def class_png(image: ShapeImage) -> tuple[PurePosixPath, bytes] | None:
    """Build the PNG of a type of regions: the class of each pixel.

    Args:
        image: the image.

    Returns:
        ``masks/<stem>.png`` and its bytes (value 0 is the background, ``n`` the class at position ``n - 1``),
        or None for an image nobody labelled.

    Raises:
        DamagedFile: if the file of a mask cannot be read.
    """
    if not (image.shapes or image.labeled):
        return None
    layers = [(item.class_number + 1, shape_mask(item, image.width, image.height)) for item in image.shapes]
    painted = class_map(layers, image.width, image.height)
    return PurePosixPath(MASKS_FOLDER, f"{mask_stem(image)}.png"), _png(painted)


def instance_png(image: ShapeImage) -> tuple[PurePosixPath, bytes, list[int]] | None:
    """Build the PNG of a type of instances: the id of the object of each pixel.

    Args:
        image: the image.

    Returns:
        ``masks/<stem>.png``, its bytes and the class number of each id (id ``n`` is the object at position
        ``n - 1``); None for an image nobody labelled.

    Raises:
        DamagedFile: if the file of a mask cannot be read.
        ShapeInvalid: if the image has more objects than a 16-bit PNG can number.
    """
    if not (image.shapes or image.labeled):
        return None
    if len(image.shapes) > WORD_MAX:
        raise ShapeInvalid(WORD_MAX)
    layers = [
        (number, shape_mask(item, image.width, image.height)) for number, item in enumerate(image.shapes, 1)
    ]
    painted = class_map(layers, image.width, image.height)
    path = PurePosixPath(MASKS_FOLDER, f"{mask_stem(image)}.png")
    return path, _png(painted), [item.class_number for item in image.shapes]


def instances_text(tables: dict[str, list[str]]) -> str:
    """Build ``instances.json``: the class of each id of each instance PNG.

    Args:
        tables: for each PNG (its path from the folder), the class name of each id in order (id ``n`` is the
            item at position ``n - 1``).

    Returns:
        The JSON text: ``{"masks/a.png": [{"id": 1, "class": "Cell"}, ...]}``.
    """
    data = {
        path: [{"id": number, "class": name} for number, name in enumerate(names, 1)]
        for path, names in tables.items()
    }
    return json.dumps(data, ensure_ascii=False, indent=1) + "\n"


def binary_pngs(image: ShapeImage, folders: Sequence[str]) -> list[tuple[PurePosixPath, bytes]]:
    """Build the binary PNG of each class of an image: the union of the pixels of its objects.

    Args:
        image: the image.
        folders: the folder name of each class, by class number.

    Returns:
        ``masks/<folder>/<stem>.png`` and its bytes (0 and 255) for each class that has an object, in the
        order of the classes; empty for an image with no object.

    Raises:
        DamagedFile: if the file of a mask cannot be read.
    """
    unions: dict[int, np.ndarray] = {}
    for item in image.shapes:
        mask = shape_mask(item, image.width, image.height)
        unions[item.class_number] = unions[item.class_number] | mask if item.class_number in unions else mask
    return [
        (PurePosixPath(MASKS_FOLDER, folders[number], f"{mask_stem(image)}.png"), _png(unions[number] * ON))
        for number in sorted(unions)
    ]
