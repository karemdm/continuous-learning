"""Offline evaluation of "Most useful first" for regions: how many labelled images does it save?

A person labels the images of a region project in some order (every region of an image, so the image is
complete) and ``sem-memory-dense`` learns again after every ``ROUND`` images. This harness replays that loop
on real images (the patch grids of ``segmentation.data.precompute``) with the family's own head (``learn``)
and
compares four ways of choosing the next ``ROUND`` images once a version exists:

- **random**: a random order (the baseline).
- **uncertain**: the images with the most uncertain patches first: the mean over the patches of
  ``1 - |2 p - 1|`` for the most likely class ``p`` (the probabilities are remapped so that the threshold of
  each class falls at 0.5, so a patch at 0.5 is a coin toss).
- **k-center**: farthest-first traversal of the image vectors (the mean of the patch tokens, normalised),
  from the labelled images.
- **mix**: blocks of ``ROUND`` picked farthest-first among the next ``POOL`` images of the uncertain ranking
  (the shape of ``ml/embeddings/ranking.py``).

The app keeps an order only with a version, so before the first version every arm labels the same random
images. Protocol per seed: a random reference (``TEST_SHARE`` of the images) is never chosen from; every arm
starts with no label and labels ``ROUND`` images per round up to ``BUDGET`` (or the pool); the patch mIoU on
the reference is measured after each round. Measures: the labelled images each arm needs to reach the mIoU
random reaches with ``REFERENCE_LABELS`` images (linear between rounds; the saving is against the images
random itself needs) and the worst difference to random at any round.

Decision rule (fixed before running): an order ships when it needs at least ``SHIP_SAVING`` (15%) fewer
labelled images than random to reach the same mIoU on at least 2 of 3 datasets.

Usage::

    python -m tools.eval.segmentation.order --data <folder of segmentation.data> [--data ...] [--out table.md]
"""

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from continuous_learning.ml.embeddings.ranking import nearest_distance
from tools.eval.classification.data import write_table
from tools.eval.classification.order import labels_to_reach
from tools.eval.segmentation.data import (
    SegData,
    learn,
    load,
    miou_of,
    probabilities,
    reference_matrices,
    split_images,
)

SEEDS = (0, 1, 2)
ROUND = 4  # images labelled between two learnings
BUDGET = 24  # images labelled at the end of a run (at most the pool)
REFERENCE_LABELS = 12  # random's mIoU at this many images is the target
POOL = 12  # candidates a block of the mix is picked from
SHIP_SAVING = 0.15
ARMS = ("random", "uncertain", "k-center", "mix")


@dataclass(frozen=True)
class Run:
    """The learning curve of one arm and seed.

    Attributes:
        labels: the labelled images after each round.
        curve: the mIoU on the reference after each round.
    """

    labels: list[int]
    curve: list[float]


def image_vectors(data: SegData) -> np.ndarray:
    """Give one vector per image: the mean of its patch tokens, normalised.

    Args:
        data: the dataset.

    Returns:
        ``(N, D)``.
    """
    rows = np.stack([image.tokens.astype(np.float32).mean(axis=0) for image in data.images])
    result: np.ndarray = rows / np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1e-12)
    return result.astype(np.float32)


def uncertainty(probs: np.ndarray) -> float:
    """Give the uncertainty of an image: the mean over its patches of ``1 - |2 p - 1|`` of the best class.

    Args:
        probs: ``(P, C)``, remapped so each threshold is at 0.5.

    Returns:
        A value in 0 to 1 (0 for an image without patches).
    """
    if not probs.size:
        return 0.0
    return float(np.mean(1.0 - np.abs(2.0 * probs.max(axis=1) - 1.0)))


def farthest_first(
    vectors: np.ndarray, candidates: Sequence[int], chosen: Sequence[int], count: int
) -> list[int]:
    """Pick images farthest (cosine) from the chosen ones and from each other.

    Args:
        vectors: the image vectors.
        candidates: the positions to pick from.
        chosen: the positions already labelled.
        count: how many to pick.

    Returns:
        The picked positions; the first one is the nearest to the mean when nothing is chosen yet.
    """
    pool = [int(position) for position in candidates]
    picks: list[int] = []
    if not pool:
        return picks
    if chosen:
        distance = nearest_distance(vectors[pool], vectors[list(chosen)])
    else:
        first = int(np.argmin(nearest_distance(vectors[pool], vectors[pool].mean(axis=0, keepdims=True))))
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
    data: SegData,
    vectors: np.ndarray,
    head: Any,
    labeled: Sequence[int],
    candidates: np.ndarray,
    rng: np.random.Generator,
) -> list[int]:
    """Pick the next ``ROUND`` images of an arm.

    Args:
        arm: one of ``ARMS``.
        data: the dataset.
        vectors: the image vectors.
        head: the current version, or None before the first.
        labeled: the labelled images.
        candidates: the images that may be picked.
        rng: the random generator (drawn once per round by every arm, so the first rounds match).

    Returns:
        The picked positions.
    """
    drawn = [int(item) for item in rng.permutation(candidates)[:ROUND]]
    if arm == "random" or head is None:
        return drawn
    if arm == "k-center":
        return farthest_first(vectors, [int(item) for item in candidates], labeled, ROUND)
    scores = np.asarray([uncertainty(probabilities(head, data.images[int(item)])) for item in candidates])
    ranking = candidates[np.argsort(-scores, kind="stable")]
    if arm == "uncertain":
        return [int(item) for item in ranking[:ROUND]]
    return farthest_first(vectors, [int(item) for item in ranking[:POOL]], labeled, ROUND)


def run(data: SegData, vectors: np.ndarray, arm: str, seed: int) -> Run:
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
    head: Any = None
    counts: list[int] = []
    curve: list[float] = []
    for _ in range(min(BUDGET, len(pool)) // ROUND):
        left = np.asarray([int(item) for item in pool if int(item) not in labeled], dtype=np.int64)
        labeled.extend(choose(arm, data, vectors, head, labeled, left, rng))
        head = learn(data, labeled, seed=seed)
        curve.append(miou_of(reference_matrices(head, data, reference).sum(axis=0)))
        counts.append(len(labeled))
    return Run(counts, curve)


def summarise(data: SegData, seeds: Sequence[int]) -> list[str]:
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
    parser.add_argument("--data", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    lines = [
        "| Data | Arm | Target (images -> mIoU) | Images to reach it (saving) | Worst difference | "
        "Mean mIoU | Last mIoU |",
        "|---|---|---|---|---|---|---|",
    ]
    for folder in args.data:
        lines.extend(summarise(load(folder), SEEDS))
    write_table(args.out, lines)


if __name__ == "__main__":
    main()
