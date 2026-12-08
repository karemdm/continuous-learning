"""Offline evaluation of rejected region suggestions in ``sem-memory-dense``: do they help the next version?

A person rejects a suggested region: "not this class here". The app already hides it on its image (a guess of
the same class that overlaps a standing rejection by IoU 0.5 is left out, ``labeling/shapes/mask_review.py``).
This harness replays the rejections on real images (the patch grids of ``segmentation.data.precompute``)
with the family's own head and measures whether the next version should also learn from them:

- **M0 nothing**: the next version learns from the same labelled images (the hiding is not measured here: it
  never touches the reference).
- **M2 negatives**: the patches of every rejected region join the training as the background, so patches that
  look like them score lower for every class everywhere.

Protocol per seed: a random reference (``TEST_SHARE`` of the images) never used to learn; the support is
``shots`` random pool images that show a region (complete images); version 1 learns and suggests for the other
pool images; a simulated reviewer opens ``reviewed`` of them and rejects every wrong suggested region (one
region per class and image, wrong when its patch IoU with the patches of that class is under 0.5); with
``noise`` it also rejects that share of the right ones (a careless click). The next version learns again from
the same support with the rejections. Measures: the patch mIoU on the reference as a paired difference to M0
with an image-bootstrap 95% interval, and the wrong regions the version suggests on the pool images nobody
reviewed.

Decision rule (fixed before running, as for boxes): M2 is adopted only if the lower bound of its difference is
above 0 in most settings and never below ``LOSS_LIMIT``.

Usage::

    python -m tools.eval.segmentation.rejections --data <folder of segmentation.data> [--data ...] [--out \
        table.md]
"""

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from tools.eval.classification.data import write_table
from tools.eval.segmentation.data import (
    SegData,
    answer,
    learn,
    load,
    miou_of,
    probabilities,
    reference_matrices,
    split_images,
)

SEEDS = (0, 1, 2)
SHOTS = (4, 8)
REVIEWED = (10, 30)
NOISE = (0.0, 0.2)
IOU = 0.5  # a suggested region is right when it overlaps the patches of its class this much
RESAMPLES = 500
LOSS_LIMIT = -0.005  # the lowest mIoU difference M2 may have (lower bound of the interval)


@dataclass(frozen=True)
class Rejection:
    """A rejected region.

    Attributes:
        image: the image position.
        label: the class label (``i + 1``).
        rows: the patches of the region.
    """

    image: int
    label: int
    rows: np.ndarray


def regions(head: Any, data: SegData, position: int) -> list[tuple[int, np.ndarray, bool]]:
    """Give the regions a version suggests on an image, one per class, and whether each is right.

    Args:
        head: the version.
        data: the dataset.
        position: the image.

    Returns:
        ``(label, patch rows, right)`` for every class with some patch.
    """
    image = data.images[position]
    guess = answer(probabilities(head, image))
    truth = image.truth
    found = []
    for label in np.unique(guess[guess > 0]):
        inside = guess == label
        actual = truth == label
        union = int((inside | actual).sum())
        right = union > 0 and int((inside & actual).sum()) / union >= IOU
        found.append((int(label), np.flatnonzero(inside), bool(right)))
    return found


def review(
    head: Any, data: SegData, images: Sequence[int], reviewed: int, noise: float, rng: np.random.Generator
) -> list[Rejection]:
    """Simulate a reviewer who rejects the wrong regions (and a share of the right ones) of some images.

    Args:
        head: the version.
        data: the dataset.
        images: the pool images it suggested for.
        reviewed: how many of them the reviewer opens.
        noise: the share of right regions rejected too.
        rng: the random generator.

    Returns:
        The rejections.
    """
    opened = rng.permutation(np.asarray(images, dtype=np.int64))[:reviewed]
    rejections = []
    for position in opened:
        for label, rows, right in regions(head, data, int(position)):
            if not right or rng.random() < noise:
                rejections.append(Rejection(int(position), label, rows))
    return rejections


def wrong_left(head: Any, data: SegData, images: Sequence[int]) -> int:
    """Count the wrong regions a version suggests on some images.

    Args:
        head: the version.
        data: the dataset.
        images: the image positions.

    Returns:
        The wrong regions.
    """
    return sum(1 for position in images for _, _, right in regions(head, data, int(position)) if not right)


def paired(first: np.ndarray, second: np.ndarray, seed: int) -> tuple[float, float, float]:
    """Give the mIoU of ``second`` minus ``first`` with an image-bootstrap 95% interval.

    Args:
        first: the confusion matrices of the baseline ``(R, C + 1, C + 1)``.
        second: those of the method, same images in the same order.
        seed: the seed of the resampling.

    Returns:
        The difference and the bounds of its interval.
    """
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(RESAMPLES):
        picked = rng.integers(0, len(first), len(first))
        diffs.append(miou_of(second[picked].sum(axis=0)) - miou_of(first[picked].sum(axis=0)))
    low, high = np.percentile(diffs, [2.5, 97.5])
    return miou_of(second.sum(axis=0)) - miou_of(first.sum(axis=0)), float(low), float(high)


def run_setting(data: SegData, seed: int, shots: int, reviewed: int, noise: float) -> dict[str, Any]:
    """Run one setting of the protocol.

    Args:
        data: the dataset.
        seed: the seed.
        shots: the labelled images of the support.
        reviewed: the images the reviewer opens.
        noise: the share of noisy rejections.

    Returns:
        ``{rejections, diff, low, high, wrong_m0, wrong_m2}``.
    """
    rng = np.random.default_rng(seed)
    reference, pool = split_images(len(data.images), seed)
    shown = [int(position) for position in rng.permutation(pool) if data.images[int(position)].has_regions]
    support = shown[:shots]
    others = [int(position) for position in pool if int(position) not in support]
    first = learn(data, support, seed=seed)
    rejections = review(first, data, others, reviewed, noise, rng)
    second = learn(data, support, [(item.image, item.rows) for item in rejections], seed=seed)
    touched = {item.image for item in rejections}
    untouched = [position for position in others if position not in touched]
    before = reference_matrices(first, data, reference)
    diff = paired(before, reference_matrices(second, data, reference), seed)
    return {
        "rejections": len(rejections),
        "diff": diff[0],
        "low": diff[1],
        "high": diff[2],
        "wrong_m0": wrong_left(first, data, untouched),
        "wrong_m2": wrong_left(second, data, untouched),
    }


def summarise(data: SegData, seeds: Sequence[int]) -> list[str]:
    """Run every setting over the seeds and give one table row per setting.

    Args:
        data: the dataset.
        seeds: the seeds.

    Returns:
        The rows: the mean difference, the lowest bound, the seeds with a gain and the wrong regions left.
    """
    rows = []
    for shots in SHOTS:
        for reviewed in REVIEWED:
            for noise in NOISE:
                found = [run_setting(data, seed, shots, reviewed, noise) for seed in seeds]
                gains = sum(1 for item in found if item["low"] > 0)
                rows.append(
                    f"| {data.name} | {shots} | {reviewed} | {noise:.0%} | "
                    f"{np.mean([item['rejections'] for item in found]):.1f} | "
                    f"{np.mean([item['diff'] for item in found]):+.3f} | "
                    f"{min(item['low'] for item in found):+.3f} | {gains}/{len(found)} | "
                    f"{np.mean([item['wrong_m0'] for item in found]):.1f} -> "
                    f"{np.mean([item['wrong_m2'] for item in found]):.1f} |"
                )
    return rows


def main() -> None:
    """Run every setting on every dataset and print the table."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    lines = [
        "| Data | Support images | Reviewed | Noise | Rejections | mIoU difference (mean) | Lowest bound | "
        "Seeds with a gain | Wrong regions left (M0 -> M2) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for folder in args.data:
        lines.extend(summarise(load(folder), SEEDS))
    write_table(args.out, lines)


if __name__ == "__main__":
    main()
