"""Geometry checks of boxes: tiny, duplicate, inside another.

A box cut by the image edge is a normal case (the editor and the import clip boxes to the image), so it is no
finding.

Boxes are the stored objects of kind ``box``: ``{"id", "class", "bbox": [x, y, width, height]}`` relative to
the image (see ``labeling/boxes/boxes.py``). Each check is a pure function of the boxes and the size of the
image.
"""

from collections.abc import Sequence

from continuous_learning.core.storage import JsonObject
from continuous_learning.labeling.boxes.boxes import BOX
from continuous_learning.labeling.boxes.review import box_iou
from continuous_learning.labeling.checks.issues import (
    DUPLICATE,
    EDGE_EPSILON,
    INSIDE,
    TINY,
    Issue,
    Limits,
)
from continuous_learning.labeling.classes.constants import DIGITS


def boxes_of(objects: Sequence[JsonObject]) -> list[tuple[str, str, list[float]]]:
    """Pick the well-formed boxes of a label.

    Args:
        objects: the ``objects`` of a label.

    Returns:
        ``(id, class id, [x, y, width, height])`` of each box, in the order of the label; an item that is not
        a box, or whose ``bbox`` is not four numbers, is left out.
    """
    found: list[tuple[str, str, list[float]]] = []
    for item in objects:
        bbox = item.get("bbox")
        if item.get("kind") != BOX or not isinstance(bbox, list) or len(bbox) != 4:
            continue
        if not all(isinstance(value, int | float) for value in bbox):
            continue
        found.append((str(item.get("id")), str(item.get("class")), [float(value) for value in bbox]))
    return found


def tiny_boxes(
    boxes: Sequence[tuple[str, str, list[float]]], width: int, height: int, limits: Limits
) -> list[Issue]:
    """Find the boxes whose area is under the threshold (a box with a side of zero has area 0).

    Args:
        boxes: ``boxes_of``.
        width: the width of the image in pixels.
        height: the height of the image in pixels.
        limits: the thresholds.

    Returns:
        One issue per box with ``area`` (the share of the image), ``min_area``, ``width_px``
        and ``height_px``.
    """
    found: list[Issue] = []
    for box_id, _, (_, _, box_width, box_height) in boxes:
        area = max(box_width, 0.0) * max(box_height, 0.0)
        if area < limits.min_area:
            values = {
                "area": round(area, DIGITS),
                "min_area": limits.min_area,
                "width_px": round(box_width * width, 2),
                "height_px": round(box_height * height, 2),
            }
            found.append(Issue(box_id, TINY, values))
    return found


def duplicate_boxes(boxes: Sequence[tuple[str, str, list[float]]], limits: Limits) -> list[Issue]:
    """Find pairs of boxes of one class whose IoU is above the threshold.

    Args:
        boxes: ``boxes_of``.
        limits: the thresholds.

    Returns:
        One issue per pair, on the later box of the label, with ``other`` (the earlier one) and ``iou``.
    """
    found: list[Issue] = []
    for later, (box_id, class_id, bbox) in enumerate(boxes):
        for other_id, other_class, other in boxes[:later]:
            if other_class != class_id:
                continue
            overlap = box_iou(bbox, other)
            if overlap > limits.duplicate_iou:
                found.append(Issue(box_id, DUPLICATE, {"other": other_id, "iou": round(overlap, DIGITS)}))
    return found


def contains(outer: Sequence[float], inner: Sequence[float]) -> bool:
    """Tell whether a box lies fully inside another (sharing a side counts as inside).

    Args:
        outer: relative ``[x, y, w, h]``.
        inner: relative ``[x, y, w, h]``.

    Returns:
        True when every side of ``inner`` is within ``outer``, allowing the rounding of stored coordinates.
    """
    return (
        inner[0] >= outer[0] - EDGE_EPSILON
        and inner[1] >= outer[1] - EDGE_EPSILON
        and inner[0] + inner[2] <= outer[0] + outer[2] + EDGE_EPSILON
        and inner[1] + inner[3] <= outer[1] + outer[3] + EDGE_EPSILON
    )


def nested_boxes(boxes: Sequence[tuple[str, str, list[float]]], limits: Limits) -> list[Issue]:
    """Find boxes fully inside another box of the same class; a pair that is already a duplicate is left out.

    Args:
        boxes: ``boxes_of``.
        limits: the thresholds.

    Returns:
        One issue per box and box around it, on the inner box, with ``other`` (the outer one) and ``share``
        (the inner area over the outer area).
    """
    found: list[Issue] = []
    for box_id, class_id, bbox in boxes:
        for other_id, other_class, other in boxes:
            if other_id == box_id or other_class != class_id or not contains(other, bbox):
                continue
            if box_iou(bbox, other) > limits.duplicate_iou:
                continue
            outer_area = other[2] * other[3]
            share = bbox[2] * bbox[3] / outer_area if outer_area > 0 else 0.0
            found.append(Issue(box_id, INSIDE, {"other": other_id, "share": round(share, DIGITS)}))
    return found


def box_issues(objects: Sequence[JsonObject], width: int, height: int, limits: Limits) -> list[Issue]:
    """Run every box check on the objects of a label.

    Args:
        objects: the ``objects`` of a label (items that are not boxes are ignored).
        width: the width of the image in pixels.
        height: the height of the image in pixels.
        limits: the thresholds.

    Returns:
        The issues: tiny, then duplicate and inside.
    """
    boxes = boxes_of(objects)
    return [
        *tiny_boxes(boxes, width, height, limits),
        *duplicate_boxes(boxes, limits),
        *nested_boxes(boxes, limits),
    ]
