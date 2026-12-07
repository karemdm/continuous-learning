"""The masks of a dataset view of segmentation, painted into a map of labels (shared by the region workers).

Every line of the view has ``objects`` of kind ``mask`` (``png``, a file the server wrote) or ``polygon``
(``points`` and ``holes``, relative coordinates). NumPy and Pillow only.
"""

from typing import Any

import numpy as np
from PIL import Image, ImageDraw


def object_pixels(item: dict[str, Any], size: tuple[int, int]) -> np.ndarray | None:
    """Give the pixels of one object.

    Args:
        item: ``{kind: mask, png}`` or ``{kind: polygon, points, holes}``.
        size: the width and height of the image.

    Returns:
        Booleans ``(height, width)``, or None for another kind.
    """
    width, height = size
    if item.get("kind") == "mask":
        with Image.open(str(item["png"])) as image:
            grey = image.convert("L")
            if grey.size != size:
                grey = grey.resize(size, Image.Resampling.NEAREST)
            return np.asarray(grey) > 0
    if item.get("kind") == "polygon" and item.get("points"):
        canvas = Image.new("L", size, 0)
        draw = ImageDraw.Draw(canvas)
        draw.polygon([(x * width, y * height) for x, y in item["points"]], fill=1)
        for hole in item.get("holes") or []:
            draw.polygon([(x * width, y * height) for x, y in hole], fill=0)
        return np.asarray(canvas) > 0
    return None


def class_map(line: dict[str, Any], classes: list[str], size: tuple[int, int]) -> np.ndarray:
    """Paint the objects of one image of the dataset view into a map of labels.

    Args:
        line: the line of the image (``objects`` with ``kind`` ``mask`` or ``polygon``).
        classes: the class ids of the job; label ``i + 1`` is ``classes[i]``, 0 the background.
        size: the width and height of the image.

    Returns:
        uint8 ``(height, width)``; the later object wins where two overlap, an object of another class is
        skipped.
    """
    width, height = size
    found = np.zeros((height, width), dtype=np.uint8)
    for item in line.get("objects") or []:
        name = str(item.get("class"))
        if name not in classes:
            continue
        pixels = object_pixels(item, size)
        if pixels is not None:
            found[pixels] = classes.index(name) + 1
    return found


def instances(
    line: dict[str, Any], classes: list[str], size: tuple[int, int]
) -> list[tuple[int, np.ndarray]]:
    """Give the objects of one image of the dataset view, one mask each.

    Args:
        line: the line of the image (``objects`` with ``kind`` ``mask`` or ``polygon``).
        classes: the class ids of the job.
        size: the width and height of the image.

    Returns:
        ``(index of the class in classes, booleans (height, width))`` per object that has pixels; an object
        of another class or of another kind is skipped.
    """
    found: list[tuple[int, np.ndarray]] = []
    for item in line.get("objects") or []:
        name = str(item.get("class"))
        if name not in classes:
            continue
        pixels = object_pixels(item, size)
        if pixels is not None and pixels.any():
            found.append((classes.index(name), pixels))
    return found
