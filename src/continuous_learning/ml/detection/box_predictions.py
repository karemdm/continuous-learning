"""Read the boxes a detection family predicted (``boxes.jsonl``) and clean them: score threshold and NMS.

``boxes.jsonl`` is the standard prediction file of ``produces: boxes`` (docs/models/README.md 2.3.2). A worker
writes one JSON object per line and per image it predicted::

    {"image_id": "a1b2c3d4e5f60718", "boxes": [{"bbox": [0.12, 0.30, 0.25, 0.18], "class": "c003",
                                                "score": 0.81}]}

``bbox`` is ``x, y, w, h`` relative to the image (origin top left), ``class`` a class id of the job and
``score`` the confidence of the model, from 0 to 1. An image the worker could not read has no line (it sent
a ``bad_image`` warning). The core trusts nothing in the file: ``read_boxes`` refuses a line that breaks the
format with ``worker_protocol`` (an id that was not asked for or is repeated, a class of another job, a score
out of range, a box that is not four finite numbers), and drops a box with no area or outside the image after
clamping it to the image, as a box a person draws (``labeling/boxes/boxes.clean_bbox``).

``clean_boxes`` then applies what every family gets from the core, whether or not it did it itself (both
steps change nothing on boxes that already pass them): the score threshold, non-maximum suppression per class
(a box that overlaps a better box of its class by ``nms_iou`` or more goes) and at most ``MAX_DETECTIONS``
boxes per image, best first.

``drop_contained`` is a step of the suggestions only (``ml/detection/detect.answers_from``), never of the
measure:
an Uncertain box that lies for the most part (``CONTAIN_SHARE`` of its own area) inside a better box of its
class is a part of the same object (the legs or the head of a person boxed twice), so it is not suggested.
NMS keeps it because the IoU of a small box with a large one is low whatever the containment. A Likely box
always stays (two objects of a class can sit one in front of the other), and so does a box that scores
higher than the one around it (a large low box around several sure ones is the doubtful one, and a person
rejects it).
"""

import json
import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from continuous_learning.core.errors import AppError
from continuous_learning.core.errors_ml import WorkerProtocol
from continuous_learning.core.storage import JsonObject
from continuous_learning.labeling.boxes.boxes import BBox, clean_bbox
from continuous_learning.ml.detection.box_matching import MAX_DETECTIONS, iou_matrix

BOXES_FILE = "boxes.jsonl"
DEFAULT_SCORE_THRESHOLD = 0.3
DEFAULT_NMS_IOU = 0.5
CONTAIN_SHARE = (
    0.8  # a suggestion with this share of its area inside a better box of its class is a part of it
)


@dataclass(frozen=True)
class PredictedBox:
    """One box a model predicted on an image.

    Attributes:
        class_id: the class id.
        bbox: ``x, y, w, h`` relative to the image, clamped to it.
        score: the confidence of the model, 0 to 1.
    """

    class_id: str
    bbox: BBox
    score: float

    def to_json(self) -> JsonObject:
        """Turn the box into the shape of ``boxes.jsonl``.

        Returns:
            ``{class, bbox, score}``.
        """
        return {"class": self.class_id, "bbox": list(self.bbox), "score": self.score}


def is_number(value: object) -> bool:
    """Tell whether a JSON value is a finite number (a boolean is not).

    Args:
        value: the value.

    Returns:
        True for a finite int or float.
    """
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def parse_box(
    item: object, classes: Collection[str], size: tuple[int, int], where: str
) -> PredictedBox | None:
    """Check one predicted box and clamp it to the image.

    Args:
        item: the JSON value of the box.
        classes: the class ids of the job.
        size: the width and height of the image in pixels.
        where: the line, for the error.

    Returns:
        The box, or None when it has no area or is outside the image once clamped.

    Raises:
        WorkerProtocol: if the box is not ``{bbox, class, score}`` with four finite numbers, a class of the
            job and a score from 0 to 1.
    """
    if not isinstance(item, dict):
        raise WorkerProtocol(f"{where}: a box is not an object")
    bbox, class_id, score = item.get("bbox"), item.get("class"), item.get("score")
    if not isinstance(bbox, list) or len(bbox) != 4 or not all(is_number(value) for value in bbox):
        raise WorkerProtocol(f"{where}: bbox is not four finite numbers")
    if class_id not in classes:
        raise WorkerProtocol(f"{where}: unknown class {class_id!r}")
    if not isinstance(score, int | float) or not is_number(score) or not 0.0 <= float(score) <= 1.0:
        raise WorkerProtocol(f"{where}: score out of range")
    try:
        clamped = clean_bbox(bbox, 0, *size)
    except AppError:
        return None
    return PredictedBox(str(class_id), clamped, round(float(score), 6))


def read_boxes(
    path: Path, classes: Collection[str], sizes: Mapping[str, tuple[int, int]]
) -> dict[str, list[PredictedBox]]:
    """Read and check a ``boxes.jsonl`` file.

    Args:
        path: the file; a missing file reads as no prediction.
        classes: the class ids of the job.
        sizes: the width and height in pixels of every image the worker was asked to predict.

    Returns:
        Image id to its boxes in the order written (an image the worker did not answer has no key).

    Raises:
        WorkerProtocol: if a line is not JSON, names an image that was not asked for (or twice), or holds a
            box that breaks the format.
    """
    if not path.is_file():
        return {}
    found: dict[str, list[PredictedBox]] = {}
    for number, text in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not text.strip():
            continue
        where = f"{path.name} line {number}"
        try:
            line = json.loads(text)
        except ValueError as error:
            raise WorkerProtocol(f"{where}: not JSON") from error
        if not isinstance(line, dict) or not isinstance(line.get("boxes"), list):
            raise WorkerProtocol(f"{where}: not {{image_id, boxes}}")
        image_id = line.get("image_id")
        if not isinstance(image_id, str) or image_id not in sizes or image_id in found:
            raise WorkerProtocol(f"{where}: unexpected image {image_id!r}")
        boxes = [parse_box(item, classes, sizes[image_id], where) for item in line["boxes"]]
        found[image_id] = [item for item in boxes if item is not None]
    return found


def suppress(boxes: Sequence[PredictedBox], nms_iou: float) -> list[PredictedBox]:
    """Non-maximum suppression per class: keep a box unless a better box of its class overlaps it enough.

    Args:
        boxes: the boxes of one image.
        nms_iou: the IoU from which the lower box goes.

    Returns:
        The boxes kept, best first (a tie keeps the order given).
    """
    ordered = sorted(boxes, key=lambda item: -item.score)
    kept: list[PredictedBox] = []
    for box in ordered:
        rivals = [item for item in kept if item.class_id == box.class_id]
        if rivals:
            overlap = iou_matrix(np.array([box.bbox]), np.array([item.bbox for item in rivals]))
            if float(overlap.max()) >= nms_iou:
                continue
        kept.append(box)
    return kept


def contained_share(inner: Sequence[float], outer: Sequence[float]) -> float:
    """Give the share of the area of a box that lies inside another one.

    Args:
        inner: relative ``[x, y, w, h]`` of the box measured.
        outer: relative ``[x, y, w, h]`` of the other box.

    Returns:
        The intersection over the area of ``inner``, from 0 to 1 (0 when ``inner`` has no area).
    """
    width = min(inner[0] + inner[2], outer[0] + outer[2]) - max(inner[0], outer[0])
    height = min(inner[1] + inner[3], outer[1] + outer[3]) - max(inner[1], outer[1])
    area = inner[2] * inner[3]
    return max(0.0, width) * max(0.0, height) / area if area > 0 else 0.0


def drop_contained(
    boxes: Sequence[PredictedBox], keep_from: float, share: float = CONTAIN_SHARE
) -> list[PredictedBox]:
    """Leave out the boxes under ``keep_from`` that lie mostly inside a better box of their class.

    Args:
        boxes: the boxes of one image, after NMS.
        keep_from: the score from which a box always stays (the Likely threshold).
        share: the share of its own area inside the better box from which a box goes.

    Returns:
        The boxes kept, in the order given.
    """
    kept: list[PredictedBox] = []
    for box in boxes:
        inside = box.score < keep_from and any(
            other.class_id == box.class_id
            and other.score > box.score
            and contained_share(box.bbox, other.bbox) >= share
            for other in boxes
        )
        if not inside:
            kept.append(box)
    return kept


def clean_boxes(
    boxes: Sequence[PredictedBox],
    score_threshold: float = DEFAULT_SCORE_THRESHOLD,
    nms_iou: float = DEFAULT_NMS_IOU,
    max_boxes: int = MAX_DETECTIONS,
) -> list[PredictedBox]:
    """Apply the score threshold, NMS per class and the cap of boxes per image.

    Args:
        boxes: the boxes of one image.
        score_threshold: the least score a box needs.
        nms_iou: the IoU of the suppression.
        max_boxes: the most boxes kept.

    Returns:
        The boxes kept, best first.
    """
    passing = [item for item in boxes if item.score >= score_threshold]
    return suppress(passing, nms_iou)[:max_boxes]
