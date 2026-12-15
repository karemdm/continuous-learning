"""The boxes a measure of boxes scored, kept next to the card (``measure_boxes.json``).

Measure scores the boxes of the measured images after NMS and before the score threshold. The answers
(``answers.json``) are the suggestions: they keep only the boxes from the threshold on, without an Uncertain
box mostly inside a better one. By group and Compare read the boxes kept here, in the order Measure measured
the images, so a group of every measured image, or one side of a comparison, gives the numbers of Measure.

A version measured before these boxes were kept has none: Measure again keeps them.
"""

from collections.abc import Sequence
from pathlib import Path

from continuous_learning.core.errors_projects import DamagedFile
from continuous_learning.core.storage import JsonObject, read_json, write_json
from continuous_learning.ml.detection.box_matching import ImageBoxes
from continuous_learning.ml.versions.models import version_dir

MEASURED_FILE = "measure_boxes.json"
FORMAT_VERSION = 1


def scored_boxes(images: Sequence[ImageBoxes], measured: Sequence[JsonObject]) -> dict[str, JsonObject]:
    """Give the boxes a measure scored, image by image, in the order it measured them.

    Args:
        images: the images of the evaluation with their predictions (after NMS, before the threshold).
        measured: the images the measure kept (``BoxMeasure.images``, each with its ``image_id``).

    Returns:
        Image id to ``{boxes: [{class, bbox, score}]}`` (the shape of an answer) for each measured image.
    """
    ids = {str(item["image_id"]) for item in measured}
    return {
        image.image_id: {
            "boxes": [
                {"class": box.label, "bbox": list(box.bbox), "score": box.score} for box in image.predictions
            ]
        }
        for image in images
        if image.image_id in ids
    }


def write_measured_boxes(project_dir: Path, number: int, boxes: dict[str, JsonObject]) -> None:
    """Keep the boxes a measure of a version scored.

    Args:
        project_dir: the project folder.
        number: the version (its folder exists).
        boxes: image id to its scored boxes (``scored_boxes``).
    """
    path = version_dir(project_dir, number) / MEASURED_FILE
    write_json(path, {"format_version": FORMAT_VERSION, "images": boxes})


def read_measured_boxes(project_dir: Path, number: int) -> dict[str, JsonObject] | None:
    """Read the boxes the measure of a version scored.

    Args:
        project_dir: the project folder.
        number: the version.

    Returns:
        Image id to ``{boxes: [{class, bbox, score}]}`` in the order of the measure, or None for a version
        measured before they were kept.

    Raises:
        DamagedFile: if the file cannot be read.
    """
    path = version_dir(project_dir, number) / MEASURED_FILE
    if not path.is_file():
        return None
    boxes = read_json(path, FORMAT_VERSION).get("images")
    if not isinstance(boxes, dict):
        raise DamagedFile(path)
    return boxes
