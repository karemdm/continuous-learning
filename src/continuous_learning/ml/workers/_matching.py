"""Matching by example in NumPy: mask embeddings, scores against the exemplars, and the tuning on the support.

The family ``det-matching-ntt`` (``workers/det_matching.py``) finds candidate regions with the automatic
masks of SAM 2.1 and describes each one with the dense tokens of DINOv2. This module holds everything after
the two networks, so it runs (and is tested) without torch:

1. **Pooling.** A mask becomes the mean of the patch tokens under it, weighted by how much of each patch it
   covers, L2-normalised (``mask_weights``, ``pool``).
2. **Scores.** A region is compared with the exemplars of every class: the mean of its ``top_k`` best cosine
   similarities. The same is done with the negative bank (regions of images marked complete that touch no
   box), and a softmax between the two, with the fixed ``TEMPERATURE``, gives a score from 0 to 1
   (``class_scores``). Without negatives the bank is the constant ``BACKGROUND_COSINE``. A region keeps its
   best class only.
3. **Guided prompts.** The automatic masks of an image never change, so a region SAM did not cut could never
   be found, whatever the examples. The patches that look most like the exemplars (``guided_points``) also
   prompt SAM, so every version looks again where its own examples point.
4. **Doubtful negatives.** A region of an image marked complete that touches no box but looks like the
   exemplars as much as they look like each other is most likely an object nobody drew; it is not used as a
   negative (``doubtful_negatives``), so one such image cannot push every score down.
5. **Tuning.** ``score_threshold`` and ``nms_iou`` are chosen on the support by leave-one-image-out: the
   regions of each support image are scored with the exemplars and negatives of the other images, kept above
   the threshold and after the suppression, and matched to the image's boxes at IoU 0.5; the pair with the
   best F1 wins (false positives only count on complete images, where an unmatched region is surely wrong).
   The regions that are a part of a larger one of their class, or the background around it, are left out
   first at each threshold (``_matching_nested``), as the prediction does with the tuned threshold.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field

import _common
import _matching_nested
import numpy as np
from PIL import Image

TEMPERATURE = 0.05  # cosine units of the softmax between a class and the negatives
BACKGROUND_COSINE = 0.5  # the negative similarity when no image marked complete gave negatives
MATCH_IOU = 0.5  # a region matches a box of its class from this IoU (the tuning and the negatives)
NEGATIVE_IOU = 0.3  # a region of a complete image is a negative when it overlaps every box less than this
THRESHOLDS = tuple(round(0.05 * step, 2) for step in range(2, 19))  # 0.10 to 0.90
NMS_CHOICES = (0.3, 0.5, 0.7)
DEFAULT_THRESHOLD = 0.5
DEFAULT_NMS = 0.5
EPSILON = 1e-12
GUIDED_POINTS = 8  # prompts placed where the patches look most like the exemplars (per image)
GUIDED_GAP = 3  # patches between two prompts (Chebyshev distance), so they spread over several objects


@dataclass
class Bank:
    """The exemplars of every class and the negatives, with the support image each one came from.

    Attributes:
        classes: the class ids, in the order of the job.
        vectors: L2-normalised exemplar embeddings ``(E, D)``.
        labels: the class index of each exemplar ``(E,)``.
        sources: the support image of each exemplar.
        negatives: L2-normalised negative embeddings ``(N, D)``.
        negative_sources: the support image of each negative.
        threshold: the tuned score threshold (the regions inside a larger one are left out from it).
    """

    classes: list[str]
    vectors: np.ndarray
    labels: np.ndarray
    sources: list[str] = field(default_factory=list)
    negatives: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float32))
    negative_sources: list[str] = field(default_factory=list)
    threshold: float = DEFAULT_THRESHOLD

    def without(self, image_id: str) -> "Bank":
        """Leave out the exemplars and negatives of one support image (the leave-one-image-out of the tuning).

        Args:
            image_id: the support image.

        Returns:
            A bank without them.
        """
        keep = np.asarray([source != image_id for source in self.sources], dtype=bool)
        keep_neg = np.asarray([source != image_id for source in self.negative_sources], dtype=bool)
        return Bank(
            self.classes,
            self.vectors[keep] if keep.size else self.vectors,
            self.labels[keep] if keep.size else self.labels,
            [source for source in self.sources if source != image_id],
            self.negatives[keep_neg] if keep_neg.size else self.negatives,
            [source for source in self.negative_sources if source != image_id],
            self.threshold,
        )


def mask_weights(mask: np.ndarray, grid: tuple[int, int]) -> np.ndarray:
    """Give how much of each patch of the token grid a mask covers.

    Both networks squash the image to a square, so the mask is resized to the grid as it is.

    Args:
        mask: boolean ``(H, W)``.
        grid: rows and columns of the token grid.

    Returns:
        float32 ``(rows, cols)`` from 0 to 1.
    """
    image = Image.fromarray(mask.astype(np.uint8) * 255)
    small = image.resize((grid[1], grid[0]), Image.Resampling.BOX)
    result: np.ndarray = np.asarray(small, dtype=np.float32) / 255.0
    return result


def pool(patches: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Average the patch tokens under a mask.

    Args:
        patches: ``(rows, cols, D)`` tokens.
        weights: ``(rows, cols)`` coverage (``mask_weights``).

    Returns:
        float32 ``(D,)``, L2-normalised; a mask too small to cover any patch takes the patch under its peak.
    """
    total = float(weights.sum())
    if total <= EPSILON:
        row, col = np.unravel_index(int(np.argmax(weights)), weights.shape)
        vector = patches[row, col].astype(np.float32)
    else:
        vector = np.tensordot(weights, patches, axes=([0, 1], [0, 1])) / total
    result: np.ndarray = _common.normalise(vector[None])[0]
    return result


def box_mask(box: Sequence[float], height: int, width: int) -> np.ndarray:
    """Fill a rectangle (the fallback when SAM gives an empty mask for an exemplar box).

    Args:
        box: ``[x0, y0, x1, y1]`` in pixels.
        height: image height.
        width: image width.

    Returns:
        boolean ``(H, W)``.
    """
    mask = np.zeros((height, width), dtype=bool)
    x0, y0 = max(0, int(box[0])), max(0, int(box[1]))
    x1, y1 = min(width, max(x0 + 1, int(round(box[2])))), min(height, max(y0 + 1, int(round(box[3]))))
    mask[y0:y1, x0:x1] = True
    return mask


def top_k_mean(similarity: np.ndarray, k: int) -> np.ndarray:
    """Average the ``k`` largest values of each row.

    Args:
        similarity: ``(R, E)``.
        k: how many to average (at most ``E``).

    Returns:
        ``(R,)``; ``-1`` for every row when ``E`` is 0.
    """
    if similarity.shape[1] == 0:
        return np.full(similarity.shape[0], -1.0, dtype=np.float32)
    count = max(1, min(k, similarity.shape[1]))
    part = np.partition(similarity, similarity.shape[1] - count, axis=1)[:, -count:]
    result: np.ndarray = part.mean(axis=1).astype(np.float32)
    return result


def class_scores(regions: np.ndarray, bank: Bank, top_k: int) -> tuple[np.ndarray, np.ndarray]:
    """Score regions against the exemplars of every class.

    Args:
        regions: L2-normalised region embeddings ``(R, D)``.
        bank: the exemplars and negatives.
        top_k: the exemplars averaged per class.

    Returns:
        The best class index ``(R,)`` (``-1`` when no class has an exemplar) and its score ``(R,)`` from 0 to
        1.
    """
    count = regions.shape[0]
    if count == 0 or bank.vectors.shape[0] == 0:
        return np.full(count, -1, dtype=np.int64), np.zeros(count, dtype=np.float32)
    similarity = regions @ bank.vectors.T
    per_class = np.full((count, len(bank.classes)), -np.inf, dtype=np.float32)
    for index in range(len(bank.classes)):
        columns = similarity[:, bank.labels == index]
        if columns.shape[1]:
            per_class[:, index] = top_k_mean(columns, top_k)
    best = np.argmax(per_class, axis=1)
    positive = per_class[np.arange(count), best]
    if bank.negatives.shape[0] and bank.negatives.shape[1] == regions.shape[1]:
        negative = top_k_mean(regions @ bank.negatives.T, top_k)
    else:
        negative = np.full(count, BACKGROUND_COSINE, dtype=np.float32)
    scores = 1.0 / (1.0 + np.exp(-(positive - negative) / TEMPERATURE))
    return best.astype(np.int64), np.clip(scores, 0.0, 1.0).astype(np.float32)


def iou_matrix(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Intersection over union of two sets of boxes.

    Args:
        first: ``(A, 4)`` as ``x, y, w, h``.
        second: ``(B, 4)`` as ``x, y, w, h``.

    Returns:
        ``(A, B)``.
    """
    if first.shape[0] == 0 or second.shape[0] == 0:
        return np.zeros((first.shape[0], second.shape[0]), dtype=np.float32)
    ax0, ay0 = first[:, 0:1], first[:, 1:2]
    ax1, ay1 = ax0 + first[:, 2:3], ay0 + first[:, 3:4]
    bx0, by0 = second[:, 0], second[:, 1]
    bx1, by1 = bx0 + second[:, 2], by0 + second[:, 3]
    width = np.clip(np.minimum(ax1, bx1) - np.maximum(ax0, bx0), 0.0, None)
    height = np.clip(np.minimum(ay1, by1) - np.maximum(ay0, by0), 0.0, None)
    inter = width * height
    union = first[:, 2:3] * first[:, 3:4] + second[:, 2] * second[:, 3] - inter
    result: np.ndarray = (inter / np.maximum(union, EPSILON)).astype(np.float32)
    return result


def suppress(boxes: np.ndarray, labels: np.ndarray, scores: np.ndarray, max_iou: float) -> list[int]:
    """Non-maximum suppression per class, best score first (ties by index).

    Args:
        boxes: ``(R, 4)`` as ``x, y, w, h``.
        labels: the class index of each box.
        scores: the score of each box.
        max_iou: a box overlapping a better one of its class by more than this is dropped.

    Returns:
        The indices kept, best first.
    """
    order = sorted(range(len(scores)), key=lambda item: (-float(scores[item]), item))
    overlap = iou_matrix(boxes, boxes)
    kept: list[int] = []
    for index in order:
        if all(labels[index] != labels[other] or overlap[index, other] <= max_iou for other in kept):
            kept.append(index)
    return kept


def count_matches(boxes: np.ndarray, labels: np.ndarray, truth: np.ndarray, truth_labels: np.ndarray) -> int:
    """Count the predictions that match a box of their class one to one, greedily in the given order.

    Args:
        boxes: predictions ``(P, 4)``, best first.
        labels: their class index.
        truth: boxes ``(T, 4)``.
        truth_labels: their class index.

    Returns:
        The true positives at ``MATCH_IOU``.
    """
    overlap = iou_matrix(boxes, truth)
    used: set[int] = set()
    found = 0
    for row in range(boxes.shape[0]):
        best, best_iou = -1, MATCH_IOU
        for col in range(truth.shape[0]):
            if col in used or truth_labels[col] != labels[row]:
                continue
            if overlap[row, col] >= best_iou:
                best, best_iou = col, float(overlap[row, col])
        if best >= 0:
            used.add(best)
            found += 1
    return found


@dataclass(frozen=True)
class SupportImage:
    """One support image as the tuning sees it.

    Attributes:
        image_id: the image.
        boxes: its region boxes ``(R, 4)`` relative ``x, y, w, h``.
        labels: the best class of each region, scored without this image.
        scores: the score of each region.
        truth: its labelled boxes ``(T, 4)``.
        truth_labels: their class index.
        complete: marked complete (an unmatched region is a false positive).
        masks: the pixels of each region ``(R, H, W)`` when the family keeps them, else None.
    """

    image_id: str
    boxes: np.ndarray
    labels: np.ndarray
    scores: np.ndarray
    truth: np.ndarray
    truth_labels: np.ndarray
    complete: bool
    masks: np.ndarray | None = None


def tune(
    images: Sequence[SupportImage], fixed_threshold: float | None = None, fixed_nms: float | None = None
) -> dict[str, float]:
    """Choose the score threshold and the NMS IoU with the best F1 on the support, leaving one image out.

    Args:
        images: the support images, scored without themselves.
        fixed_threshold: a score threshold the person chose, kept as it is (None: tuned).
        fixed_nms: an NMS IoU the person chose, kept as it is (None: tuned).

    Returns:
        ``{score_threshold, nms_iou, f1}``; the defaults (and ``f1`` 0) when no pair finds any box.
    """
    best = {"score_threshold": DEFAULT_THRESHOLD, "nms_iou": DEFAULT_NMS, "f1": 0.0}
    thresholds = THRESHOLDS if fixed_threshold is None else (fixed_threshold,)
    suppressions = NMS_CHOICES if fixed_nms is None else (fixed_nms,)
    inside = [
        _matching_nested.overlaps(
            item.boxes,
            item.labels,
            [row for row in range(len(item.scores)) if item.scores[row] >= THRESHOLDS[0]],
            item.masks,
        )
        for item in images
    ]
    parts = {
        threshold: [
            _matching_nested.nested(found, item.labels, item.scores, threshold)
            for item, found in zip(images, inside, strict=True)
        ]
        for threshold in thresholds
    }
    for nms in suppressions:
        kept = [suppress(item.boxes, item.labels, item.scores, nms) for item in images]
        for threshold in thresholds:
            found = false = missed = 0
            for item, order, left_out in zip(images, kept, parts[threshold], strict=True):
                chosen = [
                    index
                    for index in order
                    if item.scores[index] >= threshold and item.labels[index] >= 0 and index not in left_out
                ]
                boxes = item.boxes[chosen] if chosen else np.zeros((0, 4), dtype=np.float32)
                hits = count_matches(boxes, item.labels[chosen], item.truth, item.truth_labels)
                found += hits
                missed += item.truth.shape[0] - hits
                if item.complete:
                    false += len(chosen) - hits
            f1 = 2.0 * found / max(1, 2 * found + false + missed)
            if f1 > best["f1"] + 1e-9:
                best = {"score_threshold": threshold, "nms_iou": nms, "f1": round(f1, 4)}
    if fixed_threshold is not None:
        best["score_threshold"] = fixed_threshold
    if fixed_nms is not None:
        best["nms_iou"] = fixed_nms
    return best


def negatives_of(boxes: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Tell which regions of a complete image are negatives: they overlap no labelled box.

    Args:
        boxes: region boxes ``(R, 4)``.
        truth: labelled boxes ``(T, 4)``.

    Returns:
        boolean ``(R,)``.
    """
    if truth.shape[0] == 0:
        return np.ones(boxes.shape[0], dtype=bool)
    result: np.ndarray = iou_matrix(boxes, truth).max(axis=1) < NEGATIVE_IOU
    return result


def guided_points(grid: np.ndarray, exemplars: np.ndarray, count: int = GUIDED_POINTS) -> np.ndarray:
    """Choose the patches that look most like the exemplars, spread over the image, as SAM prompts.

    Args:
        grid: the patch tokens ``(rows, cols, D)``.
        exemplars: L2-normalised exemplar embeddings ``(E, D)``.
        count: the most patches to choose.

    Returns:
        int64 ``(P, 2)`` as ``(row, col)``, most similar first; empty without exemplars of the same size.
    """
    rows, cols, dim = grid.shape
    if exemplars.shape[0] == 0 or exemplars.shape[1] != dim or rows * cols == 0:
        return np.zeros((0, 2), dtype=np.int64)
    similarity = (_common.normalise(grid.reshape(rows * cols, dim)) @ exemplars.T).max(axis=1)
    picked: list[tuple[int, int]] = []
    for flat in np.argsort(-similarity, kind="stable"):
        row, col = divmod(int(flat), cols)
        if all(
            max(abs(row - other_row), abs(col - other_col)) > GUIDED_GAP for other_row, other_col in picked
        ):
            picked.append((row, col))
            if len(picked) >= count:
                break
    return np.asarray(picked, dtype=np.int64).reshape(len(picked), 2)


def doubtful_negatives(negatives: np.ndarray, exemplars: np.ndarray) -> np.ndarray:
    """Tell which negatives look like the exemplars as much as the exemplars look like each other.

    The reference is the median, over the exemplars, of the cosine to the nearest other exemplar; a negative
    at least that close to an exemplar is doubtful (an object left without a box in an image marked complete).

    Args:
        negatives: L2-normalised negative embeddings ``(N, D)``.
        exemplars: L2-normalised exemplar embeddings ``(E, D)``.

    Returns:
        boolean ``(N,)``; all False with fewer than two exemplars (no reference) or no negative.
    """
    count = negatives.shape[0]
    if count == 0 or exemplars.shape[0] < 2 or negatives.shape[1] != exemplars.shape[1]:
        return np.zeros(count, dtype=bool)
    among = exemplars @ exemplars.T
    np.fill_diagonal(among, -np.inf)
    reference = float(np.median(among.max(axis=1)))
    result: np.ndarray = (negatives @ exemplars.T).max(axis=1) >= reference
    return result
