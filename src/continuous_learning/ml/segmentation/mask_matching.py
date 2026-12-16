"""Match predicted instance masks to reference masks by mask IoU (NumPy only, one image in memory at a time).

The instance segmentation measure of the core (``ml/measure/masks.py``) is built on this module. The
matching is the one of the boxes (``ml/detection/box_matching.py``) with the IoU of the pixels instead of
the IoU of the boxes: per image and class the predictions are taken from the best score down (at most
``MAX_DETECTIONS``) and each one takes the free reference mask with the highest IoU if it reaches the
threshold, at each IoU threshold of COCO (0.50, 0.55 ... 0.95, so the mask mAP50-95 can be computed), so a
mask is matched once and a crowd of duplicates gives one hit and false positives. A region marked as a crowd
(``iscrowd`` of COCO) does not exist here: every reference mask is one object.

Masks are boolean arrays ``(height, width)``; the masks of one image must have the same size. The images are
read one by one (``match_masks`` takes an iterator), so only the masks of the image being matched are in
memory; what is kept of an image is its matched positions and the IoU of its pairs.

A reference mask flagged ``difficult`` can be left out of the measure, as the boxes are (``box_matching.py``):
a prediction is matched to the other masks first; one that matches none of them but reaches the IoU threshold
with a left-out mask is ignored (it is not in ``pairs``), and a left-out mask is never counted, missed or
listed.
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from continuous_learning.ml.detection.box_matching import (
    IGNORED,
    IOU_THRESHOLDS,
    MAX_DETECTIONS,
    UNMATCHED,
    ClassMatches,
    gather_class,
    match_boxes,
)

Mask = NDArray[np.bool_]
IOU_THRESHOLD = IOU_THRESHOLDS[0]  # the threshold of the pairs, the views, recall and precision (0.5)
CHUNK = 1 << 16  # pixels multiplied at a time, so the IoU of many masks does not copy them all as floats

__all__ = [
    "IOU_THRESHOLD",
    "ImageMasks",
    "MaskMatches",
    "MaskPrediction",
    "MaskReference",
    "mask_iou_matrix",
    "match_masks",
]


@dataclass(frozen=True)
class MaskReference:
    """A reference mask.

    Attributes:
        label: the class.
        mask: the pixels of the object, ``(height, width)``.
        difficult: the mask is left out of the measure (a miss is not counted, a prediction on it is ignored).
    """

    label: str
    mask: Mask
    difficult: bool = False


@dataclass(frozen=True)
class MaskPrediction:
    """A predicted mask.

    Attributes:
        label: the predicted class.
        mask: the pixels of the object, ``(height, width)``.
        score: the confidence of the model (higher is surer).
    """

    label: str
    mask: Mask
    score: float


@dataclass(frozen=True)
class ImageMasks:
    """The reference masks and the predictions of one image.

    Attributes:
        image_id: the image id.
        references: the reference masks.
        predictions: the predicted masks.
        group: the near-duplicate group of the image (the image is its own group when None).
        complete: the reference lists every object of the image.
    """

    image_id: str
    references: Sequence[MaskReference]
    predictions: Sequence[MaskPrediction]
    group: str | None = None
    complete: bool = True


@dataclass(frozen=True)
class MaskMatches:
    """The matches of a set of images at IoU 0.5.

    Attributes:
        classes: the matched predictions of every class (``ml/detection/box_matching.py``, one IoU threshold).
        image_ids: the image of each position, in the order the images were read.
        groups: their near-duplicate groups (None for an image that is its own group).
        complete: whether the reference of each image lists every object.
        pairs: for each image, ``(class, prediction, reference, iou)`` of every kept prediction: the reference
            is ``UNMATCHED`` for a false positive, and ``iou`` is the IoU with the matched mask, else the
            best IoU with a free mask of the class (0 when there is none). Positions are in the predictions
            and in the reference masks of the image.
        misses: for each image, ``(class, reference)`` of the reference masks no prediction took.
        scores: for each image, the score of each prediction, in the order of the image.
        best: for each image, the best IoU of each reference mask with a prediction of its class that has at
            least the score threshold (0 when there is none), in the order of the image (left-out masks not
            listed).
        left_out: for each image, how many reference masks were left out as difficult.
    """

    classes: list[ClassMatches]
    image_ids: list[str]
    groups: list[str | None]
    complete: list[bool]
    pairs: list[list[tuple[str, int, int, float]]]
    misses: list[list[tuple[str, int]]]
    scores: list[list[float]]
    best: list[list[float]]
    left_out: list[int] = field(default_factory=list)


def mask_iou_matrix(predicted: Sequence[Mask], reference: Sequence[Mask]) -> np.ndarray:
    """Compute the IoU of every predicted mask with every reference mask.

    Args:
        predicted: ``P`` boolean masks.
        reference: ``R`` boolean masks of the same size.

    Returns:
        ``(P, R)`` IoU values in 0..1 (0 where the union is empty).

    Raises:
        ValueError: if two masks have different sizes.
    """
    if not len(predicted) or not len(reference):
        return np.zeros((len(predicted), len(reference)))
    shape = predicted[0].shape
    if any(mask.shape != shape for mask in (*predicted, *reference)):
        raise ValueError("the masks of an image must have the same size")
    flat_p = [mask.reshape(-1) for mask in predicted]
    flat_r = [mask.reshape(-1) for mask in reference]
    inside = np.zeros((len(flat_p), len(flat_r)))
    for start in range(0, flat_p[0].size, CHUNK):
        part_p = np.stack([mask[start : start + CHUNK] for mask in flat_p]).astype(np.float32)
        part_r = np.stack([mask[start : start + CHUNK] for mask in flat_r]).astype(np.float32)
        inside += part_p @ part_r.T
    area_p = np.array([np.count_nonzero(mask) for mask in flat_p], dtype=np.float64)
    area_r = np.array([np.count_nonzero(mask) for mask in flat_r], dtype=np.float64)
    union = area_p[:, None] + area_r[None, :] - inside
    with np.errstate(divide="ignore", invalid="ignore"):
        overlap: np.ndarray = np.where(union > 0, inside / union, 0.0)
    return overlap


def match_image_masks(
    image: ImageMasks, label: str, max_detections: int, score_threshold: float, best: list[float]
) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray, int], list[tuple[str, int, int, float]]]:
    """Match the predictions of one class in one image.

    Args:
        image: the image.
        label: the class.
        max_detections: the most predictions kept (the best ones).
        score_threshold: the predictions with a lower score do not count for ``best``.
        best: the best IoU of each reference mask of the image; the masks of the class are updated here.

    Returns:
        The part of the class (``box_matching.gather_class``: kept predictions, their scores, the matched
        reference positions ``(T, P)`` at each of ``IOU_THRESHOLDS`` (row 0 is IoU 0.5) and the number of
        reference masks) and the ``(class, prediction, reference, iou)`` of every kept prediction at IoU 0.5
        (the ones on a left-out mask are not listed; the count of reference masks leaves the left-out ones
        out).
    """
    own = [index for index, item in enumerate(image.references) if item.label == label]
    found = [index for index, item in enumerate(image.predictions) if item.label == label]
    scores = np.array([image.predictions[index].score for index in found], dtype=np.float64)
    order = np.argsort(-scores, kind="mergesort")[:max_detections]
    kept = np.array([found[index] for index in order], dtype=np.int64)
    iou = mask_iou_matrix(
        [image.predictions[index].mask for index in kept], [image.references[index].mask for index in own]
    )
    left_out = np.array([image.references[index].difficult for index in own], dtype=bool)
    partner = match_boxes(iou, IOU_THRESHOLDS, left_out)
    sentinel = np.array([*own, UNMATCHED], dtype=np.int64)  # index -1 reads the last item: UNMATCHED
    taken = np.where(partner == IGNORED, IGNORED, sentinel[partner])
    strong = scores[order] >= score_threshold
    if strong.any():
        for column, position in enumerate(own):
            best[position] = float(iou[strong, column].max())
    used = set(partner[0][partner[0] >= 0].tolist())
    free = [column for column in range(len(own)) if column not in used and not left_out[column]]
    pairs: list[tuple[str, int, int, float]] = []
    for row, prediction in enumerate(kept):
        hit = int(partner[0, row])
        if hit == IGNORED:
            continue  # on a left-out mask: not a hit, not a false positive
        if hit >= 0:
            value = float(iou[row, hit])
        else:
            value = float(iou[row, free].max()) if free else 0.0
        pairs.append((label, int(prediction), int(taken[0, row]), value))
    return (kept, scores[order], taken, len(own) - int(left_out.sum())), pairs


def match_masks(
    images: Iterable[ImageMasks],
    max_detections: int = MAX_DETECTIONS,
    labels: Sequence[str] | None = None,
    score_threshold: float = 0.0,
) -> MaskMatches:
    """Match the predictions of every image, class by class, reading one image at a time.

    Args:
        images: the images with their masks (a generator is read once and each image is dropped after it
            was matched).
        max_detections: the most predictions kept per image and class (the best ones).
        labels: the classes to measure; by default every class of a reference mask or a prediction.
        score_threshold: the score from which a prediction counts for ``MaskMatches.best``.

    Returns:
        The ``MaskMatches``; ``classes`` has one entry per class in alphabetical order.
    """
    parts: dict[str, dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, int]]] = {}
    ids: list[str] = []
    groups: list[str | None] = []
    complete: list[bool] = []
    pairs: list[list[tuple[str, int, int, float]]] = []
    misses: list[list[tuple[str, int]]] = []
    scores: list[list[float]] = []
    bests: list[list[float]] = []
    left: list[int] = []
    for number, image in enumerate(images):
        seen = {item.label for item in image.references} | {item.label for item in image.predictions}
        taken: set[int] = set()
        best = [0.0] * len(image.references)
        image_pairs: list[tuple[str, int, int, float]] = []
        for label in sorted(seen if labels is None else seen & set(labels)):
            part, label_pairs = match_image_masks(image, label, max_detections, score_threshold, best)
            parts.setdefault(label, {})[number] = part
            image_pairs.extend(label_pairs)
            taken.update(item[2] for item in label_pairs if item[2] != UNMATCHED)
        ids.append(image.image_id)
        groups.append(image.group)
        complete.append(image.complete)
        pairs.append(sorted(image_pairs, key=lambda item: item[1]))
        misses.append(
            [
                (item.label, position)
                for position, item in enumerate(image.references)
                if position not in taken and not item.difficult and (labels is None or item.label in labels)
            ]
        )
        left.append(
            sum(item.difficult for item in image.references if labels is None or item.label in labels)
        )
        scores.append([item.score for item in image.predictions])
        bests.append(
            [value for value, item in zip(best, image.references, strict=True) if not item.difficult]
        )
    empty = (np.zeros(0, dtype=np.int64), np.zeros(0), np.zeros((len(IOU_THRESHOLDS), 0), dtype=np.int64), 0)
    names = sorted(parts if labels is None else labels)
    classes = [
        gather_class(label, [parts.get(label, {}).get(number, empty) for number in range(len(ids))])
        for label in names
    ]
    return MaskMatches(classes, ids, groups, complete, pairs, misses, scores, bests, left)
