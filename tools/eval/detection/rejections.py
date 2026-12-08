"""Offline evaluation of rejected box suggestions in ``det-matching-ntt``: do they help the next version?

A person rejects a suggested box: "not this class here". This harness replays it on real images (the regions
of ``detection.data.precompute``) with the family's own matching (``workers/_matching.py``) and compares
three ways
of using the rejections in the next learning:

- **M0 nothing**: the next version is the same.
- **M1 mask**: a box the next version suggests on the image where a box of the same class was rejected, and
  that overlaps it (IoU 0.5), is not suggested; nothing else changes.
- **M1 + M2 negatives**: the mask, and the rejected region joins the negatives of its class: a region scores
  against the class with the general negatives and the rejections of that class (the same top-k mean and
  softmax), so regions that look like a rejected one score lower for that class everywhere.

Protocol per seed: a random reference (``TEST_SHARE`` of the images) never used to learn; the support is
picked from the rest until every class has ``shots`` boxes (complete images, as imported with "These files
list every object"); version 1 learns, tunes and suggests for the other pool images; a simulated reviewer
opens ``reviewed`` of them and rejects every wrong suggested box (no box of its class at IoU 0.5); with
``noise`` it also rejects that share more boxes among the right ones (a careless click). The next version
learns again from the same support with the rejections. Measures: the repeat rate (rejected boxes suggested
again on their image), the wrong suggested boxes left on the other pool images, and the mAP50 on the reference
as a paired difference to M0 with an image-bootstrap 95% interval (mAP50 from the boxes after NMS, before the
threshold, as the app measures).

Decision rule (fixed before running): M1 is adopted when its repeat rate is 0 and the lower bound of its
difference is at least ``LOSS_LIMIT`` (the reference is never masked, so it is 0). M2 is adopted only if its
lower bound is above 0 in most settings and never below ``LOSS_LIMIT``.

Usage::

    python -m tools.eval.detection.rejections --regions <folder of detection.data> [--regions ...] [--out \
        table.md]
"""

import argparse
import importlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from continuous_learning.ml.detection.box_matching import Detection, ImageBoxes, Reference, average_precision
from tools.eval.classification.data import write_table
from tools.eval.detection.data import DetData, DetImage, load, pick_support, split_images

matching: Any = importlib.import_module("_matching")  # detection.data put the worker folder on the path

SEEDS = (0, 1, 2, 3, 4)
SHOTS = (5, 10)
REVIEWED = (10, 30)
NOISES = (0.0, 0.2)
TOP_K = 5
RESAMPLES = 300
LOSS_LIMIT = -0.005  # the lowest mAP50 difference a method may have (lower bound of the interval)
METHODS = ("M0", "M1", "M2")


@dataclass
class Model:
    """One version of the family, as the worker builds it, with the rejections it learned from.

    Attributes:
        bank: the exemplars and the general negatives.
        tuned: ``{score_threshold, nms_iou, f1}``.
        rejected: the rejected regions ``(Q, D)`` (used by M2 only).
        rejected_labels: the class each one was rejected as ``(Q,)``.
    """

    bank: Any
    tuned: dict[str, float]
    rejected: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float32))
    rejected_labels: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))


@dataclass(frozen=True)
class Rejection:
    """One rejected suggestion.

    Attributes:
        image: the position of its image.
        region: the region it came from.
        label: the class it was suggested as.
    """

    image: int
    region: int
    label: int


def class_negative_scores(regions: np.ndarray, model: Model, top_k: int) -> tuple[np.ndarray, np.ndarray]:
    """Score regions with the negatives of each class: the general ones and that class's rejections (M2).

    Without rejections it gives the same classes and scores as ``_matching.class_scores``.

    Args:
        regions: region embeddings ``(R, D)``.
        model: the version.
        top_k: the exemplars (and negatives) averaged.

    Returns:
        The best class ``(R,)`` (``-1`` without exemplars) and its score ``(R,)``.
    """
    bank = model.bank
    if model.rejected.shape[0] == 0:
        result: tuple[np.ndarray, np.ndarray] = matching.class_scores(regions, bank, top_k)
        return result
    count, classes = regions.shape[0], len(bank.classes)
    if count == 0 or bank.vectors.shape[0] == 0:
        return np.full(count, -1, dtype=np.int64), np.zeros(count, dtype=np.float32)
    general = regions @ bank.negatives.T if bank.negatives.shape[0] else np.zeros((count, 0), np.float32)
    background = np.full((count, 1), matching.BACKGROUND_COSINE, np.float32)
    rejected = regions @ model.rejected.T
    scores = np.zeros((count, classes), dtype=np.float32)
    for index in range(classes):
        columns = (regions @ bank.vectors.T)[:, bank.labels == index]
        if not columns.shape[1]:
            continue
        positive = matching.top_k_mean(columns, top_k)
        own = rejected[:, model.rejected_labels == index]
        pool = np.concatenate([general if general.shape[1] else background, own], axis=1)
        negative = matching.top_k_mean(pool, top_k)
        scores[:, index] = 1.0 / (1.0 + np.exp(-(positive - negative) / matching.TEMPERATURE))
    best = np.argmax(scores, axis=1)
    return best.astype(np.int64), scores[np.arange(count), best]


def learn(data: DetData, support: list[int], rejections: list[Rejection], method: str) -> Model:
    """Build and tune a version on the support, as ``Family.build_bank`` and ``fit`` do.

    Args:
        data: the dataset.
        support: the support image positions (complete).
        rejections: the rejections the version learns from (used by M2 only).
        method: ``M0``, ``M1`` or ``M2``.

    Returns:
        The version.
    """
    vectors: list[np.ndarray] = []
    labels: list[int] = []
    sources: list[str] = []
    negatives: list[np.ndarray] = []
    negative_sources: list[str] = []
    for position in support:
        image = data.images[position]
        vectors.extend(image.exemplars)
        labels.extend(int(label) for label in image.labels)
        sources.extend([image.image_id] * image.labels.shape[0])
        negative = matching.negatives_of(image.boxes, image.truth)
        negatives.extend(image.vectors[negative])
        negative_sources.extend([image.image_id] * int(negative.sum()))
    dim = data.images[support[0]].vectors.shape[1]
    bank = matching.Bank(
        data.classes,
        np.asarray(vectors, dtype=np.float32).reshape(-1, dim),
        np.asarray(labels, dtype=np.int64),
        sources,
        np.asarray(negatives, dtype=np.float32).reshape(-1, dim),
        negative_sources,
    )
    model = Model(bank, {})
    if method == "M2" and rejections:
        model.rejected = np.stack([data.images[item.image].vectors[item.region] for item in rejections])
        model.rejected_labels = np.asarray([item.label for item in rejections], dtype=np.int64)
    scored = []
    for position in support:
        image = data.images[position]
        alone = Model(bank.without(image.image_id), {}, model.rejected, model.rejected_labels)
        best, scores = class_negative_scores(image.vectors, alone, TOP_K)
        scored.append(
            matching.SupportImage(image.image_id, image.boxes, best, scores, image.truth, image.labels, True)
        )
    model.tuned = matching.tune(scored)
    return model


def predict(model: Model, image: DetImage) -> list[tuple[int, int, float]]:
    """Give the boxes of an image after the suppression, best first.

    Args:
        model: the version.
        image: the image.

    Returns:
        ``(region, class, score)`` of each box kept.
    """
    best, scores = class_negative_scores(image.vectors, model, TOP_K)
    order = matching.suppress(image.boxes, best, scores, float(model.tuned["nms_iou"]))
    return [(index, int(best[index]), float(scores[index])) for index in order if best[index] >= 0]


def masked(image: DetImage, found: list[tuple[int, int, float]], rejections: list[Rejection]) -> list[Any]:
    """Drop the boxes that overlap a rejected box of their class on the image (M1).

    Args:
        image: the image.
        found: its boxes (``predict``).
        rejections: the rejections of this image.

    Returns:
        The boxes left.
    """
    if not rejections:
        return found
    rejected = image.boxes[[item.region for item in rejections]]
    overlap = matching.iou_matrix(image.boxes[[item[0] for item in found]].reshape(-1, 4), rejected)
    return [
        item
        for row, item in enumerate(found)
        if not any(
            overlap[row, col] >= matching.MATCH_IOU and rejections[col].label == item[1]
            for col in range(len(rejections))
        )
    ]


def is_right(image: DetImage, region: int, label: int) -> bool:
    """Tell whether a suggested box matches a box of its class (IoU 0.5).

    Args:
        image: the image.
        region: the region of the box.
        label: its class.

    Returns:
        True for a right box.
    """
    truth = image.truth[image.labels == label]
    return bool(truth.shape[0]) and float(matching.iou_matrix(image.boxes[[region]], truth).max()) >= 0.5


def suggested(model: Model, image: DetImage) -> list[tuple[int, int, float]]:
    """Give the boxes a person would see: after the suppression and the threshold.

    Args:
        model: the version.
        image: the image.

    Returns:
        ``(region, class, score)``.
    """
    return [item for item in predict(model, image) if item[2] >= float(model.tuned["score_threshold"])]


def review(
    model: Model, data: DetData, pool: list[int], reviewed: int, noise: float, rng: np.random.Generator
) -> list[Rejection]:
    """Simulate a reviewer: open ``reviewed`` pool images with suggestions and reject the wrong boxes.

    Args:
        model: version 1.
        data: the dataset.
        pool: the pool images that got suggestions.
        reviewed: how many images are opened.
        noise: the share of extra rejections that hit a right box.
        rng: the random generator.

    Returns:
        The rejections.
    """
    rejections: list[Rejection] = []
    right: list[Rejection] = []
    candidates = [position for position in rng.permutation(pool) if suggested(model, data.images[position])]
    for position in candidates[:reviewed]:
        image = data.images[position]
        for region, label, _ in suggested(model, image):
            target = right if is_right(image, region, label) else rejections
            target.append(Rejection(int(position), region, label))
    extra = int(round(noise * len(rejections)))
    if extra and right:
        picked = rng.choice(len(right), min(extra, len(right)), replace=False)
        rejections.extend(right[int(index)] for index in picked)
    return rejections


def reference_boxes(model: Model, data: DetData, reference: np.ndarray) -> list[ImageBoxes]:
    """Predict the reference images for the mAP50.

    Args:
        model: the version.
        data: the dataset.
        reference: the reference image positions.

    Returns:
        The boxes of each reference image.
    """
    result = []
    for position in reference:
        image = data.images[int(position)]
        truth = [
            Reference(data.classes[int(label)], [float(value) for value in box])
            for box, label in zip(image.truth, image.labels, strict=True)
        ]
        found = [
            Detection(data.classes[label], [float(value) for value in image.boxes[region]], score)
            for region, label, score in predict(model, image)
        ]
        result.append(ImageBoxes(image.image_id, truth, found))
    return result


def map50(images: list[ImageBoxes]) -> float:
    """Give the mAP50 of a set of images (0 when no class has a box).

    Args:
        images: the boxes.

    Returns:
        The mAP50.
    """
    value = average_precision(images).map50
    return 0.0 if np.isnan(value) else float(value)


def paired(first: list[ImageBoxes], second: list[ImageBoxes], seed: int) -> tuple[float, float, float]:
    """Give the mAP50 of ``second`` minus ``first`` with an image-bootstrap 95% interval.

    Args:
        first: the boxes of the baseline.
        second: the boxes of the method, same images in the same order.
        seed: the seed of the resampling.

    Returns:
        The difference and the bounds of its interval.
    """
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(RESAMPLES):
        picked = rng.integers(0, len(first), len(first))
        diffs.append(map50([second[i] for i in picked]) - map50([first[i] for i in picked]))
    low, high = np.percentile(diffs, [2.5, 97.5])
    return map50(second) - map50(first), float(low), float(high)


def wrong_left(
    model: Model, data: DetData, images: list[int], rejections: list[Rejection], mask: bool
) -> int:
    """Count the wrong boxes a version suggests on a set of images.

    Args:
        model: the version.
        data: the dataset.
        images: the image positions.
        rejections: the rejections (for the mask).
        mask: apply the mask.

    Returns:
        The wrong suggested boxes.
    """
    total = 0
    for position in images:
        image = data.images[position]
        found = suggested(model, image)
        if mask:
            found = masked(image, found, [item for item in rejections if item.image == position])
        total += sum(1 for region, label, _ in found if not is_right(image, region, label))
    return total


def repeats(model: Model, data: DetData, rejections: list[Rejection], mask: bool) -> float:
    """Give the share of the rejected boxes the version suggests again on their image.

    Args:
        model: the version.
        data: the dataset.
        rejections: the rejections.
        mask: apply the mask.

    Returns:
        The repeat rate (0 without rejections).
    """
    if not rejections:
        return 0.0
    again = 0
    for item in rejections:
        image = data.images[item.image]
        found = suggested(model, image)
        if mask:
            found = masked(image, found, [other for other in rejections if other.image == item.image])
        boxes = image.boxes[[region for region, _, _ in found]].reshape(-1, 4)
        overlap = matching.iou_matrix(image.boxes[[item.region]], boxes)
        again += any(
            overlap[0, col] >= matching.MATCH_IOU and found[col][1] == item.label for col in range(len(found))
        )
    return again / len(rejections)


def run_setting(data: DetData, seed: int, shots: int, reviewed: int, noise: float) -> dict[str, Any]:
    """Run one setting of the protocol.

    Args:
        data: the dataset.
        seed: the seed.
        shots: the boxes per class of the support.
        reviewed: the images the reviewer opens.
        noise: the share of noisy rejections.

    Returns:
        ``{rejections, M0..M2: {repeat, wrong, diff, low, high}}``.
    """
    rng = np.random.default_rng(seed)
    reference, pool = split_images(len(data.images), seed)
    support = pick_support(data, pool, shots, rng)
    others = [int(position) for position in pool if int(position) not in support]
    first = learn(data, support, [], "M0")
    rejections = review(first, data, others, reviewed, noise, rng)
    rejected_images = {item.image for item in rejections}
    untouched = [position for position in others if position not in rejected_images]
    base = reference_boxes(first, data, reference)
    row: dict[str, Any] = {"rejections": len(rejections)}
    for method in METHODS:
        model = first if method != "M2" else learn(data, support, rejections, "M2")
        mask = method != "M0"
        diff = (0.0, 0.0, 0.0)
        if method == "M2":
            diff = paired(base, reference_boxes(model, data, reference), seed)
        row[method] = {
            "repeat": repeats(model, data, rejections, mask),
            "wrong": wrong_left(model, data, untouched, rejections, mask),
            "diff": diff[0],
            "low": diff[1],
            "high": diff[2],
        }
    return row


def summary(rows: list[dict[str, Any]]) -> list[str]:
    """Turn the settings of one dataset into table lines, one per method.

    Args:
        rows: the outcomes of every setting.

    Returns:
        Markdown lines.
    """
    lines = []
    for method in METHODS:
        items = [row[method] for row in rows]
        base = sum(row["M0"]["wrong"] for row in rows)
        wrong = sum(item["wrong"] for item in items)
        gains = sum(1 for item in items if item["low"] > 0)
        lines.append(
            f"| {method} | {np.mean([item['repeat'] for item in items]):.3f} | {wrong / max(1, base):.3f} | "
            f"{min(item['diff'] for item in items):.4f}; {min(item['low'] for item in items):.4f} | "
            f"{np.mean([item['diff'] for item in items]):.4f} | {gains} of {len(items)} |"
        )
    return lines


def main() -> None:
    """Run every setting on every dataset and print the table."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--regions", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    lines = [
        "| Data | Method | Repeat rate | Wrong boxes left elsewhere (vs M0) | mAP50 difference (worst; "
        "lowest bound) | Mean difference | Settings with a gain (bound above 0) |",
        "|---|---|---|---|---|---|---|",
    ]
    for folder in args.regions:
        data = load(folder)
        rows = [
            run_setting(data, seed, shots, reviewed, noise)
            for seed in SEEDS
            for shots in SHOTS
            for reviewed in REVIEWED
            for noise in NOISES
        ]
        count = int(np.mean([row["rejections"] for row in rows]))
        lines.extend(f"| {data.name} ({count} rejections) {line[1:]}" for line in summary(rows))
    write_table(args.out, lines)


if __name__ == "__main__":
    main()
