"""Offline evaluation of "Most useful first" for boxes: how many labelled images does it save against random?

A person labels the images of a detection project in some order (every object of an image, so the image is
complete) and ``det-matching-ntt`` learns again after every ``ROUND`` images. This harness replays that loop
on real images (the regions of ``detection.data.precompute``) with the family's own matching (as
``detection.rejections.learn`` builds it) and compares four ways of choosing the next ``ROUND`` images:

- **random**: a random order (the baseline).
- **uncertain**: the images with the most expected errors first: the sum over the boxes the version keeps
  after the suppression of ``1 - |2 s - 1|`` (a score near 0.5 is a coin toss; random before the first
  version).
- **k-center**: farthest-first traversal of the image vectors (the mean of the region vectors of the image,
  normalised), from the labelled images, with or without a version.
- **mix**: farthest-first before the first version, then blocks of ``ROUND`` picked farthest-first among the
  next ``POOL`` images of the uncertain ranking (the shape of ``ml/embeddings/ranking.py``).

Protocol per seed: a random reference (``TEST_SHARE`` of the images) is never chosen from; every arm starts
with no label and labels ``ROUND`` images per round up to ``BUDGET`` (or the pool); the mAP50 on the reference
is measured after each round (from the boxes after the suppression, before the threshold, as the app
measures). Measures: the labelled images each arm needs to reach the mAP50 random reaches with
``REFERENCE_LABELS`` images (linear between rounds; the saving is against the images random itself needs) and
the worst difference to random at any round.

Decision rule (fixed before running): an order ships when it needs at least ``SHIP_SAVING`` (15%) fewer
labelled images than random to reach the same mAP50 on at least 2 of 3 datasets.

Usage::

    python -m tools.eval.detection.order --regions <folder of detection.data> [--regions ...] [--out table.md]
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from continuous_learning.ml.embeddings.ranking import nearest_distance
from tools.eval.classification.data import write_table
from tools.eval.classification.order import labels_to_reach
from tools.eval.detection.data import DetData, load, split_images
from tools.eval.detection.rejections import Model, learn, map50, predict, reference_boxes

SEEDS = (0, 1, 2, 3, 4)
ROUND = 5  # images labelled between two learnings
BUDGET = 40  # images labelled at the end of a run (at most the pool)
REFERENCE_LABELS = 20  # random's mAP50 at this many images is the target
POOL = 15  # candidates a block of the mix is picked from
SHIP_SAVING = 0.15
ARMS = ("random", "uncertain", "k-center", "mix")


@dataclass(frozen=True)
class Run:
    """The learning curve of one arm and seed.

    Attributes:
        labels: the labelled images after each round.
        curve: the mAP50 on the reference after each round.
    """

    labels: list[int]
    curve: list[float]


def image_vectors(data: DetData) -> np.ndarray:
    """Give one vector per image: the mean of its region vectors, normalised (zero without regions).

    Args:
        data: the dataset.

    Returns:
        ``(N, D)``.
    """
    dim = next(image.vectors.shape[1] for image in data.images if image.vectors.size)
    rows = np.zeros((len(data.images), dim), dtype=np.float32)
    for row, image in enumerate(data.images):
        if image.vectors.size:
            mean = image.vectors.mean(axis=0)
            rows[row] = mean / max(float(np.linalg.norm(mean)), 1e-12)
    return rows


def expected_errors(model: Model, data: DetData, positions: np.ndarray) -> np.ndarray:
    """Give the expected errors of each image: the sum of ``1 - |2 s - 1|`` over the boxes the version keeps.

    Args:
        model: the version.
        data: the dataset.
        positions: the images.

    Returns:
        One value per image (0 for an image with no box).
    """
    return np.asarray(
        [
            sum(1.0 - abs(2.0 * score - 1.0) for _, _, score in predict(model, data.images[int(position)]))
            for position in positions
        ],
        dtype=np.float64,
    )


def farthest_first(vectors: np.ndarray, candidates: np.ndarray, chosen: list[int], count: int) -> list[int]:
    """Pick images farthest (cosine) from the chosen ones and from each other.

    Args:
        vectors: the image vectors.
        candidates: the positions to pick from.
        chosen: the positions already labelled.
        count: how many to pick.

    Returns:
        The picked positions; the first one is the nearest to the mean when nothing is chosen yet.
    """
    picks: list[int] = []
    pool = [int(position) for position in candidates]
    if not pool:
        return picks
    if chosen:
        distance = nearest_distance(vectors[pool], vectors[chosen])
    else:
        mean = vectors[pool].mean(axis=0, keepdims=True)
        first = int(np.argmin(nearest_distance(vectors[pool], mean)))
        picks.append(pool[first])
        distance = nearest_distance(vectors[pool], vectors[[pool[first]]])
    while len(picks) < min(count, len(pool)):
        distance[[pool.index(item) for item in picks]] = -1.0
        best = int(np.argmax(distance))
        picks.append(pool[best])
        distance = np.minimum(distance, nearest_distance(vectors[pool], vectors[[pool[best]]]))
    return picks


def choose(
    arm: str,
    data: DetData,
    vectors: np.ndarray,
    model: Model | None,
    labeled: list[int],
    candidates: np.ndarray,
    rng: np.random.Generator,
) -> list[int]:
    """Pick the next ``ROUND`` images of an arm.

    Args:
        arm: one of ``ARMS``.
        data: the dataset.
        vectors: the image vectors.
        model: the current version, or None before the first.
        labeled: the labelled images.
        candidates: the images that may be picked.
        rng: the random generator.

    Returns:
        The picked positions.
    """
    if arm == "random" or (arm == "uncertain" and model is None):
        return [int(item) for item in rng.permutation(candidates)[:ROUND]]
    if arm == "k-center" or model is None:
        return farthest_first(vectors, candidates, labeled, ROUND)
    ranking = candidates[np.argsort(-expected_errors(model, data, candidates), kind="stable")]
    if arm == "uncertain":
        return [int(item) for item in ranking[:ROUND]]
    return farthest_first(vectors, ranking[:POOL], labeled, ROUND)


def run(data: DetData, vectors: np.ndarray, arm: str, seed: int) -> Run:
    """Replay the labelling loop with one arm.

    Args:
        data: the dataset.
        vectors: the image vectors.
        arm: one of ``ARMS``.
        seed: the seed of the reference and of the random draws.

    Returns:
        The learning curve.
    """
    reference, pool = split_images(len(data.images), seed)
    rng = np.random.default_rng(seed + 7)
    labeled: list[int] = []
    model: Model | None = None
    counts: list[int] = []
    curve: list[float] = []
    for _ in range(min(BUDGET, len(pool)) // ROUND):
        left = np.asarray([int(item) for item in pool if int(item) not in labeled], dtype=np.int64)
        labeled.extend(choose(arm, data, vectors, model, labeled, left, rng))
        with_boxes = [position for position in labeled if data.images[position].labels.size]
        model = learn(data, labeled, [], "M0") if with_boxes else None
        curve.append(map50(reference_boxes(model, data, reference)) if model is not None else 0.0)
        counts.append(len(labeled))
    return Run(counts, curve)


def summarise(data: DetData, seeds: tuple[int, ...]) -> list[str]:
    """Run every arm over the seeds and give one table row per arm.

    Args:
        data: the dataset.
        seeds: the seeds.

    Returns:
        The rows.
    """
    vectors = image_vectors(data)
    runs = {arm: [run(data, vectors, arm, seed) for seed in seeds] for arm in ARMS}
    labels = runs["random"][0].labels
    curves = {arm: np.mean([item.curve for item in found], axis=0) for arm, found in runs.items()}
    reference = min(REFERENCE_LABELS, labels[-1] // 2 // ROUND * ROUND)
    target = float(np.interp(reference, labels, curves["random"]))
    baseline = labels_to_reach(labels, curves["random"], target) or float(reference)
    rows = []
    for arm in ARMS:
        needed = labels_to_reach(labels, curves[arm], target)
        saving = "never" if needed is None else f"{needed:.0f} ({1.0 - needed / baseline:+.0%})"
        worst = float(np.min(curves[arm] - curves["random"]))
        rows.append(
            f"| {data.name} | {arm} | {reference} -> {target:.3f} | {saving} | {worst:+.3f} | "
            f"{float(np.mean(curves[arm])):.3f} | {curves[arm][-1]:.3f} |"
        )
    return rows


def main() -> None:
    """Run every arm on every dataset and print the table."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--regions", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    lines = [
        "| Data | Arm | Target (images -> mAP50) | Images to reach it (saving) | Worst difference | "
        "Mean mAP50 | Last mAP50 |",
        "|---|---|---|---|---|---|---|",
    ]
    for folder in args.regions:
        lines.extend(summarise(load(folder), SEEDS))
    write_table(args.out, lines)


if __name__ == "__main__":
    main()
