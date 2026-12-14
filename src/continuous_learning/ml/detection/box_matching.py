"""Match predicted boxes to reference boxes and compute COCO-style average precision (NumPy only).

The detection measure of the core (``ml/measure/boxes.py``) is built on this module. The rules are
those of the COCO evaluation, so the numbers can be compared with any other tool that follows it:

- **Matching** is done per image and per class. The predictions are taken from the best score to the worst
  (ties keep their order) and each one is matched to the not yet matched reference box with the highest IoU,
  provided the IoU reaches the threshold. A reference box is matched at most once, so a crowd of duplicate
  predictions on one object gives one true positive and the rest false positives. At most
  ``MAX_DETECTIONS`` predictions per image and class are kept (the best ones).
- **Left-out boxes** (a reference box with ``difficult`` on, when the measure leaves them out, as the VOC
  evaluation does): a prediction is matched to the other boxes first; one that matches none of them but
  reaches the IoU threshold with a left-out box is *ignored* (not a true positive, not a false positive), and
  a left-out box is never counted as a reference box, so a miss of it is not a miss.
- **Average precision** of a class is the mean precision at 101 recall points (0, 0.01 ... 1), taken from
  the precision envelope (the best precision at that recall or higher) of the predictions of all images
  sorted by score. A class without reference boxes has no AP (NaN) and is left out of the means.
- **mAP50** is the mean over classes of the AP at IoU 0.5; **mAP50-95** also averages the ten IoU thresholds
  0.50, 0.55 ... 0.95.

Boxes are ``[x, y, width, height]`` in any unit (IoU does not change with the scale of each axis), as in
``labeling/boxes/boxes.py``. The recall points are ``i / 100`` (not ``linspace``), so a recall that is
exactly a point is never missed by rounding.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

IOU_THRESHOLDS: tuple[float, ...] = tuple(round(0.5 + 0.05 * step, 2) for step in range(10))
RECALL_POINTS = np.arange(101) / 100.0
MAX_DETECTIONS = 100
UNMATCHED = -1
# a prediction that matched a left-out (difficult) reference box: neither a hit nor a false alarm
IGNORED = -2


@dataclass(frozen=True)
class Reference:
    """A reference box.

    Attributes:
        label: the class.
        bbox: ``[x, y, width, height]``.
        difficult: the box is left out of the measure (a miss is not counted, a prediction on it is ignored).
    """

    label: str
    bbox: Sequence[float]
    difficult: bool = False


def reference_from(item: Mapping[str, Any], leave_out_difficult: bool = False) -> Reference:
    """Make the reference box of a stored box.

    Args:
        item: the stored box (``class``, ``bbox`` and, when on, ``difficult``).
        leave_out_difficult: leave the box out of the measure when it is flagged difficult.

    Returns:
        The reference box.
    """
    return Reference(str(item["class"]), item["bbox"], leave_out_difficult and bool(item.get("difficult")))


@dataclass(frozen=True)
class Detection:
    """A predicted box.

    Attributes:
        label: the predicted class.
        bbox: ``[x, y, width, height]``.
        score: the confidence of the model (higher is surer).
    """

    label: str
    bbox: Sequence[float]
    score: float


@dataclass(frozen=True)
class ImageBoxes:
    """The reference boxes and the predictions of one image.

    Attributes:
        image_id: the image id.
        references: the reference boxes.
        predictions: the predicted boxes.
        group: the near-duplicate group of the image (the image is its own group when None).
        complete: the reference lists every object of the image (an unmatched prediction is then surely a
            false positive; on an image that is not complete it may be a real object nobody drew).
    """

    image_id: str
    references: Sequence[Reference]
    predictions: Sequence[Detection]
    group: str | None = None
    complete: bool = True


@dataclass(frozen=True)
class ClassMatches:
    """The predictions of one class over all images, matched, in order of score (best first).

    Attributes:
        label: the class.
        image: ``(N,)`` position of the image of each prediction in the list given to ``match_dataset``.
        prediction: ``(N,)`` position of each prediction in the predictions of its image.
        score: ``(N,)`` the scores.
        reference: ``(T, N)`` for each IoU threshold, the position (in the references of its image) of the
            reference box matched to each prediction, or ``UNMATCHED``.
        references: ``(I,)`` how many reference boxes of the class each image has (left-out ones not counted).
    """

    label: str
    image: np.ndarray
    prediction: np.ndarray
    score: np.ndarray
    reference: np.ndarray
    references: np.ndarray

    @property
    def matched(self) -> np.ndarray:
        """Tell which predictions are true positives, ``(T, N)``.

        Returns:
            True where the prediction was matched to a reference box at that IoU threshold.
        """
        flags: np.ndarray = self.reference >= 0
        return flags

    @property
    def ignored(self) -> np.ndarray:
        """Tell which predictions matched a left-out reference box, ``(T, N)``.

        Returns:
            True where the prediction is neither a true positive nor a false positive at that IoU threshold.
        """
        flags: np.ndarray = self.reference == IGNORED
        return flags


@dataclass(frozen=True)
class ClassAp:
    """The average precision of one class.

    Attributes:
        label: the class.
        ap50: the AP at IoU 0.5.
        ap50_95: the AP averaged over the IoU thresholds 0.5 to 0.95.
        images: how many images have a reference box of the class.
        instances: how many reference boxes of the class there are.
    """

    label: str
    ap50: float
    ap50_95: float
    images: int
    instances: int


@dataclass(frozen=True)
class ApSummary:
    """The average precision of a set of images.

    Attributes:
        map50: mean of the per-class AP at IoU 0.5 (NaN when no class has a reference box).
        map50_95: mean of the per-class AP over the IoU thresholds (NaN as above).
        classes: the classes that have reference boxes, in alphabetical order.
    """

    map50: float
    map50_95: float
    classes: tuple[ClassAp, ...]


def iou_matrix(predicted: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Compute the IoU of every predicted box with every reference box.

    Args:
        predicted: ``(P, 4)`` boxes ``[x, y, width, height]``.
        reference: ``(R, 4)`` boxes ``[x, y, width, height]``.

    Returns:
        ``(P, R)`` IoU values in 0..1 (0 where the union is empty).
    """
    px, py, pw, ph = (predicted[:, None, column] for column in range(4))
    rx, ry, rw, rh = (reference[None, :, column] for column in range(4))
    width = np.clip(np.minimum(px + pw, rx + rw) - np.maximum(px, rx), 0.0, None)
    height = np.clip(np.minimum(py + ph, ry + rh) - np.maximum(py, ry), 0.0, None)
    inside = width * height
    union = pw * ph + rw * rh - inside
    with np.errstate(divide="ignore", invalid="ignore"):
        overlap: np.ndarray = np.where(union > 0, inside / union, 0.0)
    return overlap


def match_boxes(
    iou: np.ndarray, thresholds: Sequence[float] = IOU_THRESHOLDS, left_out: np.ndarray | None = None
) -> np.ndarray:
    """Match predictions (rows, best score first) to reference boxes (columns), greedily as COCO does.

    Args:
        iou: ``(P, R)`` IoU of each prediction with each reference box, the rows in order of score.
        thresholds: the IoU thresholds.
        left_out: ``(R,)`` True for a reference box that is left out of the measure (None for none). A
            prediction is matched to the other boxes first; failing that, one that reaches the threshold with
            a left-out box (which may be reached by many predictions) is ``IGNORED``.

    Returns:
        ``(T, P)`` position of the reference box matched to each prediction, ``UNMATCHED`` or ``IGNORED``.
        Among boxes with the same IoU the last one wins, as in the COCO code.
    """
    count, size = iou.shape
    matched = np.full((len(thresholds), count), UNMATCHED, dtype=np.int64)
    if not count or not size:
        return matched
    skipped = np.zeros(size, dtype=bool) if left_out is None else np.asarray(left_out, dtype=bool)
    for step, threshold in enumerate(thresholds):
        limit = min(threshold, 1.0 - 1e-10)
        taken = skipped.copy()
        for row in range(count):
            free = np.where(taken, -1.0, iou[row])
            best = size - 1 - int(np.argmax(free[::-1]))
            if free[best] >= limit:
                matched[step, row] = best
                taken[best] = True
            elif skipped.any() and np.max(iou[row][skipped]) >= limit:
                matched[step, row] = IGNORED
    return matched


def match_image_class(
    image: ImageBoxes, label: str, thresholds: Sequence[float], max_detections: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Match the predictions of one class in one image.

    Args:
        image: the image.
        label: the class.
        thresholds: the IoU thresholds.
        max_detections: the most predictions kept (the best ones).

    Returns:
        The positions of the kept predictions in the image (best score first), their scores, the matched
        reference positions ``(T, P)`` (``UNMATCHED`` for none, ``IGNORED`` for a left-out box) and how many
        reference boxes the class has (the left-out ones not counted).
    """
    own = [index for index, item in enumerate(image.references) if item.label == label]
    found = [index for index, item in enumerate(image.predictions) if item.label == label]
    scores = np.array([image.predictions[index].score for index in found], dtype=np.float64)
    order = np.argsort(-scores, kind="mergesort")[:max_detections]
    kept = np.array([found[index] for index in order], dtype=np.int64)
    predicted = np.array([image.predictions[index].bbox for index in kept], dtype=np.float64).reshape(-1, 4)
    truth = np.array([image.references[index].bbox for index in own], dtype=np.float64).reshape(-1, 4)
    left_out = np.array([image.references[index].difficult for index in own], dtype=bool)
    partner = match_boxes(iou_matrix(predicted, truth), thresholds, left_out)
    sentinel = np.array([*own, UNMATCHED], dtype=np.int64)  # index -1 reads the last item: UNMATCHED
    mapped = np.where(partner == IGNORED, IGNORED, sentinel[partner])
    return kept, scores[order], mapped, len(own) - int(left_out.sum())


def gather_class(
    label: str,
    parts: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray, int]],
    steps: int = len(IOU_THRESHOLDS),
) -> ClassMatches:
    """Gather the matched predictions of one class over all images, in score order (best first).

    Args:
        label: the class.
        parts: for each image, in order, what ``match_image_class`` gave: the kept predictions, their scores,
            the matched reference positions ``(T, P)`` and the number of reference boxes of the class.
        steps: the number of IoU thresholds (``T``).

    Returns:
        The ``ClassMatches`` of the class.
    """
    positions = [part[0] for part in parts]
    scores = [part[1] for part in parts]
    partners = [part[2] for part in parts]
    owners = [np.full(len(part[0]), number, dtype=np.int64) for number, part in enumerate(parts)]
    score_all = np.concatenate(scores) if scores else np.zeros(0)
    best_first = np.argsort(-score_all, kind="mergesort")
    return ClassMatches(
        label=label,
        image=np.concatenate(owners)[best_first] if owners else np.zeros(0, dtype=np.int64),
        prediction=np.concatenate(positions)[best_first] if positions else np.zeros(0, dtype=np.int64),
        score=score_all[best_first],
        reference=(
            np.concatenate(partners, axis=1)[:, best_first]
            if partners
            else np.zeros((steps, 0), dtype=np.int64)
        ),
        references=np.array([part[3] for part in parts], dtype=np.int64),
    )


def match_dataset(
    images: Sequence[ImageBoxes],
    thresholds: Sequence[float] = IOU_THRESHOLDS,
    max_detections: int = MAX_DETECTIONS,
) -> list[ClassMatches]:
    """Match the predictions of every image, class by class, and gather them by class in score order.

    Args:
        images: the reference boxes and predictions of each image.
        thresholds: the IoU thresholds.
        max_detections: the most predictions kept per image and class (the best ones).

    Returns:
        One ``ClassMatches`` per class that has a reference box or a prediction, in alphabetical order.
    """
    labels = sorted(
        {item.label for image in images for item in image.references}
        | {item.label for image in images for item in image.predictions}
    )
    return [
        gather_class(
            label,
            [match_image_class(image, label, thresholds, max_detections) for image in images],
            len(thresholds),
        )
        for label in labels
    ]


def interpolated_ap(matched: np.ndarray, n_reference: int, ignored: np.ndarray | None = None) -> np.ndarray:
    """Compute the 101-point interpolated average precision at each IoU threshold.

    Args:
        matched: ``(T, N)`` True where a prediction is a true positive, the columns in order of score
            (best first).
        n_reference: how many reference boxes the class has.
        ignored: ``(T, N)`` True for a prediction that is neither a hit nor a false positive (None for none).

    Returns:
        ``(T,)`` AP per threshold, or NaN for all when the class has no reference box.
    """
    steps = matched.shape[0]
    if n_reference == 0:
        return np.full(steps, np.nan)
    true_positive = np.cumsum(matched, axis=1)
    false_positive = np.cumsum(~matched if ignored is None else ~matched & ~ignored, axis=1)
    recall = true_positive / n_reference
    precision = true_positive / np.maximum(true_positive + false_positive, 1)
    envelope = np.maximum.accumulate(precision[:, ::-1], axis=1)[:, ::-1]
    padded = np.concatenate([envelope, np.zeros((steps, 1))], axis=1)  # past the last recall: precision 0
    ap = np.empty(steps)
    for step in range(steps):
        points = np.searchsorted(recall[step], RECALL_POINTS, side="left")
        ap[step] = padded[step, points].mean()
    return ap


def summarize(matches: Sequence[ClassMatches]) -> ApSummary:
    """Compute mAP50, mAP50-95 and the AP of each class.

    Args:
        matches: the result of ``match_dataset`` (with the default IoU thresholds).

    Returns:
        The ``ApSummary``; classes without reference boxes are left out.
    """
    rows: list[ClassAp] = []
    for item in matches:
        total = int(item.references.sum())
        if not total:
            continue
        ap = interpolated_ap(item.matched, total, item.ignored)
        rows.append(
            ClassAp(
                label=item.label,
                ap50=float(ap[0]),
                ap50_95=float(ap.mean()),
                images=int((item.references > 0).sum()),
                instances=total,
            )
        )
    if not rows:
        return ApSummary(float("nan"), float("nan"), ())
    return ApSummary(
        map50=float(np.mean([row.ap50 for row in rows])),
        map50_95=float(np.mean([row.ap50_95 for row in rows])),
        classes=tuple(rows),
    )


def average_precision(images: Sequence[ImageBoxes], max_detections: int = MAX_DETECTIONS) -> ApSummary:
    """Match and score the predictions of a set of images.

    Args:
        images: the reference boxes and predictions of each image.
        max_detections: the most predictions kept per image and class.

    Returns:
        The ``ApSummary`` (mAP50, mAP50-95 and the AP of each class with n).
    """
    return summarize(match_dataset(images, IOU_THRESHOLDS, max_detections))
