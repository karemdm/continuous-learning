"""The box measures of the DETR fine-tuning workers: centre boxes, IoU, average precision and mAP50.

Boxes are relative ``x, y, w, h`` unless a function says otherwise.
"""

import numpy as np

MATCH_IOU = 0.5  # the IoU of a true box in the validation mAP50
Target = tuple[np.ndarray, np.ndarray]
Found = tuple[np.ndarray, np.ndarray, np.ndarray]


def to_centres(boxes: np.ndarray) -> np.ndarray:
    """Turn relative ``x, y, w, h`` boxes into ``cx, cy, w, h``.

    Args:
        boxes: ``(n, 4)``.

    Returns:
        ``(n, 4)`` float32.
    """
    result = boxes.astype(np.float32).copy()
    result[:, 0] += result[:, 2] / 2
    result[:, 1] += result[:, 3] / 2
    return result


def iou(box: np.ndarray, others: np.ndarray) -> np.ndarray:
    """Give the IoU of one relative ``x, y, w, h`` box with several.

    Args:
        box: ``(4,)``.
        others: ``(n, 4)``.

    Returns:
        ``(n,)``.
    """
    x0 = np.maximum(box[0], others[:, 0])
    y0 = np.maximum(box[1], others[:, 1])
    x1 = np.minimum(box[0] + box[2], others[:, 0] + others[:, 2])
    y1 = np.minimum(box[1] + box[3], others[:, 1] + others[:, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    union = box[2] * box[3] + others[:, 2] * others[:, 3] - inter
    result: np.ndarray = np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)
    return result


def average_precision(hits: list[tuple[float, bool]], positives: int) -> float:
    """Give the all-point interpolated average precision of ranked detections.

    Args:
        hits: ``(score, true)`` of every detection of a class.
        positives: the true boxes of the class.

    Returns:
        The AP, from 0 to 1.
    """
    if positives == 0 or not hits:
        return 0.0
    ranked = sorted(hits, key=lambda item: -item[0])
    true = np.cumsum([1.0 if hit else 0.0 for _, hit in ranked])
    recall = np.concatenate([[0.0], true / positives])
    precision = np.concatenate([[1.0], true / np.arange(1, len(ranked) + 1)])
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    return float(np.sum((recall[1:] - recall[:-1]) * precision[1:]))


def map50(truth: dict[str, Target], found: dict[str, Found], classes: int) -> float:
    """Give the mAP50 of predictions: the mean AP at IoU 0.5 of the classes with a true box.

    Args:
        truth: image id to its relative ``x, y, w, h`` boxes and class numbers.
        found: image id to its predicted boxes, classes and scores.
        classes: the number of classes.

    Returns:
        The mAP50, 0 when no class has a true box.
    """
    values = []
    for number in range(classes):
        hits: list[tuple[float, bool]] = []
        positives = 0
        for image_id, (boxes, labels) in truth.items():
            true = boxes[labels == number]
            positives += len(true)
            predicted, predicted_labels, scores = found.get(
                image_id, (np.zeros((0, 4)), np.zeros(0), np.zeros(0))
            )
            mine = np.flatnonzero(predicted_labels == number)
            taken = np.zeros(len(true), bool)
            for row in mine[np.argsort(-scores[mine], kind="stable")]:
                overlap = iou(predicted[row], true) if len(true) else np.zeros(0)
                best = int(np.argmax(overlap)) if len(overlap) else -1
                hit = best >= 0 and overlap[best] >= MATCH_IOU and not taken[best]
                if hit:
                    taken[best] = True
                hits.append((float(scores[row]), bool(hit)))
        if positives:
            values.append(average_precision(hits, positives))
    return float(np.mean(values)) if values else 0.0


def mean_best_overlap(overlaps: list[np.ndarray]) -> float:
    """Give the mean over the true objects of their best overlap with a prediction, whatever the threshold.

    Unlike the AP it moves while no prediction reaches the match threshold, so it tells two epochs apart
    when the AP is the same.

    Args:
        overlaps: one ``(predictions, true objects)`` overlap matrix per image and class.

    Returns:
        The mean best overlap, 0 for a true object nothing overlaps; 0 without true objects.
    """
    best = [grid.max(axis=0) if len(grid) else np.zeros(grid.shape[1]) for grid in overlaps if grid.shape[1]]
    return float(np.mean(np.concatenate(best))) if best else 0.0


def mean_iou(truth: dict[str, Target], found: dict[str, Found], classes: int) -> float:
    """Give the mean best IoU of the true boxes with a predicted box of the same class.

    Args:
        truth: image id to its relative ``x, y, w, h`` boxes and class numbers.
        found: image id to its predicted boxes, classes and scores.
        classes: the number of classes.

    Returns:
        The mean over the true boxes of their best IoU (0 when none is found); 0 without true boxes.
    """
    empty = (np.zeros((0, 4)), np.zeros(0), np.zeros(0))
    grids = []
    for number in range(classes):
        for image_id, (boxes, labels) in truth.items():
            true = boxes[labels == number]
            predicted, predicted_labels, _ = found.get(image_id, empty)
            mine = predicted[predicted_labels == number]
            grids.append(np.array([iou(box, mine) for box in true]).reshape(len(true), len(mine)).T)
    return mean_best_overlap(grids)
