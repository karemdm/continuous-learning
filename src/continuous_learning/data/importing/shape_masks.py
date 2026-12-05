"""Reading a folder of images with their mask PNG files: a class per pixel value.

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
"""

import os
from pathlib import Path

import numpy as np

from continuous_learning.data.images import EXTENSIONS, Candidate
from continuous_learning.data.importing.box_scan import image_size
from continuous_learning.data.importing.box_yolo import read_names
from continuous_learning.data.importing.mask_import import mask_values
from continuous_learning.data.importing.shape_scan import (
    MASKS,
    SHAPE_INVALID,
    VALUES,
    ImageShapes,
    RawShape,
    ShapeScan,
)
from continuous_learning.data.masks import (
    MASK_EXTENSIONS,
    MASK_FOLDERS,
    MAX_VALUES,
    confirm_pairs,
    find_pairs,
)

SMOOTHED = 255  # the value a smoothed 0/255 mask is read as
SMOOTHED_SPLIT = 128  # its pixels from this value on are the region


def _files(root: Path) -> list[Path]:
    """List the images and candidate masks under a folder.

    Args:
        root: the folder.

    Returns:
        The files, folder by folder in name order (hidden folders and ``._`` files left out).
    """
    found: list[Path] = []
    wanted = set(EXTENSIONS) | MASK_EXTENSIONS
    for folder, subfolders, files in os.walk(root):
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
        ValueError: if it is not an image.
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
    pairs, _ = confirm_pairs(find_pairs([(str(path.parent), path.name) for path in files]), files)
    by_image = pairs.of_image()
    masks = set(pairs.masks) | set(pairs.ambiguous)
    found: list[tuple[ImageShapes, Path, dict[int, int]]] = []
    unlisted = 0
    for position, path in enumerate(files):
        if position in masks or path.suffix.lower() not in EXTENSIONS:
            continue
        size = image_size(path)
        if position not in by_image or size is None:
            unlisted += 1
            continue
        entry = ImageShapes(Candidate(path, path.name, str(path.parent)), size)
        mask = files[by_image[position][0]]
        try:
            counts = mask_counts(mask)
        except (OSError, ValueError, SyntaxError):
            entry.refused.append(SHAPE_INVALID)
            counts = {}
        found.append((entry, mask, counts))
    smoothed = is_smoothed([counts for _, _, counts in found], names)
    for entry, mask, counts in found:
        entry.shapes.extend(value_shapes(mask, list(counts), names, smoothed))
    items = [entry for entry, _, _ in found]
    return ShapeScan(MASKS, items, names, [], unlisted, names_file, orphans=len(pairs.ambiguous))
