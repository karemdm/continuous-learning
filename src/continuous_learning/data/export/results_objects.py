"""The answers of a model of boxes, polygons and masks: each object in pixels, and the COCO file of them all.

A box answer has a ``bbox`` relative to the image; a mask or region answer keeps its pixels in a PNG of the
project (``masks/<image id>/``), traced here into polygons for COCO. The ``bbox`` written is in pixels,
``[x, y, width, height]`` from the top left, as COCO has it.
"""

from collections.abc import Sequence
from pathlib import Path

from continuous_learning.core.storage import JsonObject
from continuous_learning.data.formats.shapes import ShapeItem, outlines
from continuous_learning.data.media.image_records import ImageRecord
from continuous_learning.labeling.classes.review import LIKELY, UNCERTAIN
from continuous_learning.labeling.shapes.mask_files import resolve
from continuous_learning.projects.project_models import ProjectClass

BOX = "box"
LEVEL_WORDS: dict[str, str] = {LIKELY: "Likely", UNCERTAIN: "Uncertain"}
DIGITS = 2  # decimals of a coordinate in pixels


def pixels(bbox: Sequence[float], width: int, height: int) -> list[float]:
    """Turn a relative ``bbox`` into pixels.

    Args:
        bbox: ``x, y, width, height`` relative to the image.
        width: the width of the image in pixels.
        height: the height of the image in pixels.

    Returns:
        ``[x, y, width, height]`` in pixels.
    """
    x, y, w, h = (float(value) for value in bbox[:4])
    return [
        round(x * width, DIGITS),
        round(y * height, DIGITS),
        round(w * width, DIGITS),
        round(h * height, DIGITS),
    ]


def segmentation(folder: Path, record: ImageRecord, guess: JsonObject) -> list[list[float]]:
    """Trace the pixels of a mask answer into polygons.

    Args:
        folder: the folder of the project.
        record: the image.
        guess: the answer, with its ``png``.

    Returns:
        The rings ``[x1, y1, x2, y2, ...]`` in pixels; empty for a box or a mask whose file is gone.
    """
    if guess.get("kind") == BOX:
        return []
    png = resolve(folder, record.id, str(guess.get("png", "")))
    if png is None or not png.is_file():
        return []
    rings = outlines(ShapeItem(0, "mask", png=png), record.width, record.height)
    return [
        [round(value, DIGITS) for x, y in ring for value in (x * record.width, y * record.height)]
        for ring in rings
        if len(ring) >= 3
    ]


def objects_of(
    folder: Path, record: ImageRecord, guesses: Sequence[JsonObject], classes: dict[str, ProjectClass]
) -> JsonObject:
    """Build the answer of an image of boxes, polygons and masks.

    Args:
        folder: the folder of the project.
        record: the image.
        guesses: its answers (each object a model suggests).
        classes: the classes of the type by id.

    Returns:
        ``image_id``, ``file``, ``width``, ``height``, ``version`` and ``objects`` (``answer``, ``class_id``,
        ``bbox`` in pixels, ``level`` in words, ``score`` and, for a mask, ``segmentation``).
    """
    found: list[JsonObject] = []
    for guess in guesses:
        class_id = str(guess.get("class") or "")
        item: JsonObject = {
            "answer": classes[class_id].name if class_id in classes else "",
            "class_id": class_id,
            "bbox": pixels(guess.get("bbox") or (0, 0, 0, 0), record.width, record.height),
            "level": LEVEL_WORDS.get(str(guess.get("level")), ""),
            "score": round(float(guess.get("score") or 0.0), 4),
        }
        rings = segmentation(folder, record, guess)
        if rings:
            item["segmentation"] = rings
        found.append(item)
    versions = [int(guess["model"]) for guess in guesses if guess.get("model") is not None]
    return {
        "image_id": record.id,
        "file": record.name,
        "width": record.width,
        "height": record.height,
        "version": max(versions) if versions else None,
        "objects": found,
    }


def object_cells(row: JsonObject) -> JsonObject:
    """Give the cells of the CSV row of an image of objects.

    Args:
        row: the answer of the image (``objects_of``).

    Returns:
        ``image_id``, ``file``, ``objects`` (how many), ``likely``, ``uncertain`` and ``version``.
    """
    objects = row["objects"]
    assert isinstance(objects, list)
    return {
        "image_id": row["image_id"],
        "file": row["file"],
        "objects": len(objects),
        "likely": sum(1 for item in objects if item["level"] == LEVEL_WORDS[LIKELY]),
        "uncertain": sum(1 for item in objects if item["level"] == LEVEL_WORDS[UNCERTAIN]),
        "version": row["version"],
    }


def coco_results(classes: Sequence[ProjectClass], rows: Sequence[JsonObject]) -> JsonObject:
    """Build the COCO file of the answers.

    Args:
        classes: the classes of the type, in order (category ids from 1).
        rows: the answers of the images (``objects_of``).

    Returns:
        ``images``, ``categories`` and ``annotations``, each annotation with its ``score``.
    """
    category = {item.id: number for number, item in enumerate(classes, 1)}
    images: list[JsonObject] = []
    annotations: list[JsonObject] = []
    for image_number, row in enumerate(rows, 1):
        images.append(
            {"id": image_number, "file_name": row["file"], "width": row["width"], "height": row["height"]}
        )
        objects = row["objects"]
        assert isinstance(objects, list)
        for item in objects:
            if item["class_id"] not in category:
                continue
            bbox = item["bbox"]
            annotations.append(
                {
                    "id": len(annotations) + 1,
                    "image_id": image_number,
                    "category_id": category[item["class_id"]],
                    "bbox": bbox,
                    "area": round(bbox[2] * bbox[3], DIGITS),
                    "iscrowd": 0,
                    "score": item["score"],
                    "segmentation": item.get("segmentation", []),
                }
            )
    categories = [{"id": number, "name": item.name} for number, item in enumerate(classes, 1)]
    return {"images": images, "categories": categories, "annotations": annotations}
