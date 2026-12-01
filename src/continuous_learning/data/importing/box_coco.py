"""Reading boxes from a COCO file: ``images``, ``annotations`` and ``categories`` in one JSON.

``images[].file_name`` is looked for next to the JSON, under ``images`` there and, when the person names one,
in the folder of images (``ImageIndex``). Each annotation's ``bbox`` is ``[x, y, width, height]`` in pixels of
the image (top left origin); it is converted with the size the image really has. The class of an annotation is
the name of its ``category_id`` in ``categories`` (the id itself when the category is missing).

An annotation with ``iscrowd`` set is a region, not an object: it is refused (``box_crowd``). One with no
``bbox`` (a segmentation only) is refused (``box_shape``) and one whose ``bbox`` is not four numbers is
refused (``box_invalid``). An image the file lists with no annotation is imported with no boxes and is *not*
marked complete: COCO does not say whether nobody annotated it or it has no object.
"""

import json
import math
from pathlib import Path
from typing import Any

from continuous_learning.core.errors import BoxFileNotReadable
from continuous_learning.data.images import EXTENSIONS, Candidate
from continuous_learning.data.importing.box_scan import (
    COCO,
    CROWD,
    INVALID,
    SHAPE,
    BoxScan,
    ImageBoxes,
    ImageIndex,
    RawBox,
    image_size,
    relative_box,
)

FILE_MAX = 1024 * 1024 * 1024  # a COCO file larger than this is refused instead of read whole


def _number(value: Any) -> float | None:
    """Read a finite number.

    Args:
        value: any JSON value.

    Returns:
        The number as a float, or None when it is not a finite number (a boolean is not one).
    """
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        return None
    return float(value)


def _load(path: Path) -> dict[str, Any]:
    """Read the JSON of a COCO file.

    Args:
        path: the file.

    Returns:
        The top-level object.

    Raises:
        BoxFileNotReadable: if the file is too large, is not UTF-8 JSON or is not a COCO file (an object with
            a list of ``images`` and a list of ``annotations``).
    """
    try:
        if path.stat().st_size > FILE_MAX:
            raise BoxFileNotReadable(str(path))
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as error:  # a UnicodeDecodeError is a ValueError
        raise BoxFileNotReadable(str(path)) from error
    if not isinstance(data, dict) or not isinstance(data.get("images"), list):
        raise BoxFileNotReadable(str(path))
    if not isinstance(data.get("annotations", []), list):
        raise BoxFileNotReadable(str(path))
    return data


def _categories(data: dict[str, Any]) -> dict[Any, str]:
    """Map the ``category_id`` of the file to its name.

    Args:
        data: the COCO object.

    Returns:
        The names by id (a category with no name is named by its id).
    """
    names: dict[Any, str] = {}
    for item in data.get("categories", []):
        if isinstance(item, dict) and isinstance(item.get("id"), int | str):
            names[item["id"]] = str(item.get("name", item["id"])).strip() or str(item["id"])
    return names


def _box(annotation: dict[str, Any], name: str, size: tuple[int, int]) -> RawBox | str:
    """Turn one annotation into a box, or say why it is not one.

    Args:
        annotation: the COCO annotation.
        name: the class name of its category.
        size: the size of the image in pixels.

    Returns:
        The box, or the reason it was refused (``box_crowd``, ``box_shape`` or ``box_invalid``).
    """
    if annotation.get("iscrowd") in (1, True):
        return CROWD
    raw = annotation.get("bbox")
    if raw is None:
        return SHAPE
    if not isinstance(raw, list) or len(raw) != 4:
        return INVALID
    values = [_number(item) for item in raw]
    if any(item is None for item in values):
        return INVALID
    x, y, width, height = (float(item) for item in values if item is not None)
    return RawBox(name, relative_box(x, y, width, height, size))


def scan_coco(path: Path, images_folder: Path | None = None) -> BoxScan:
    """Read a COCO file: the images it lists that exist, with their boxes.

    Args:
        path: the JSON file.
        images_folder: the folder of the images when they are not next to the file, or None.

    Returns:
        The scan; images listed but not found (or not images) are in ``missing`` (the ones whose name matches
        several files, in ``ambiguous``) and an annotation of an image the file does not list is left out.

    Raises:
        BoxFileNotReadable: if the file is not a COCO file.
    """
    data = _load(path)
    names = _categories(data)
    index = ImageIndex([*([images_folder] if images_folder is not None else []), path.parent])
    found: dict[Any, ImageBoxes] = {}
    sizes: dict[Any, tuple[int, int]] = {}
    missing: list[str] = []
    ambiguous: list[str] = []
    by_file: dict[Path, ImageBoxes] = {}
    for item in data["images"]:
        if not isinstance(item, dict) or not isinstance(item.get("id"), int | str):
            continue
        if not isinstance(item.get("file_name"), str):
            continue
        file = index.find(item["file_name"])
        size = image_size(file) if file is not None and file.suffix.lower() in EXTENSIONS else None
        if file is None or size is None:
            (ambiguous if file is None and index.is_ambiguous(item["file_name"]) else missing).append(
                item["file_name"]
            )
            continue
        entry = by_file.setdefault(file, ImageBoxes(Candidate(file, file.name, str(file.parent))))
        found[item["id"]] = entry
        sizes[item["id"]] = size
    for annotation in data.get("annotations", []):
        if not isinstance(annotation, dict):
            continue
        key, category = annotation.get("image_id"), annotation.get("category_id")
        if not isinstance(key, int | str) or key not in found:
            continue
        name = names.get(category, str(category)) if isinstance(category, int | str) else str(category)
        made = _box(annotation, name, sizes[key])
        if isinstance(made, str):
            found[key].refused.append(made)
        else:
            found[key].boxes.append(made)
    ordered = sorted(by_file.values(), key=lambda entry: str(entry.candidate.path))
    return BoxScan(COCO, ordered, list(names.values()), missing, ambiguous=ambiguous)
