"""Cross-fitting: count a level on images that did not choose it.

A goal ("catch at least 90% of the defect images") or a target share right ("95% right") turns into the
threshold or the Likely level of a new version on its own images kept to measure. Counting what that level
does on the same images is optimistic: the level was picked to look good there, mostly with few images.

Cross-fitting splits the images kept to measure into ``FOLDS`` parts. For each part the level is chosen
again on the other parts and counted on that part only, so every image is counted once, by a level it did not
help to choose; the counts of the parts add up. The version still uses the level chosen on all its images: the
cross-fitted counts say what to expect from that choice on new images.

The parts keep each group (a physical part or a near-duplicate group) whole, the groups that hold a flagged
image (a defect image, a right answer) spread first so every part sees both sides. When the groups cannot give
every training part both sides, the images are split one by one instead, each side spread evenly. The split is
seeded, so the same images always give the same counts.
"""

from collections.abc import Sequence

import numpy as np

from continuous_learning.ml.measure.measure import SEED

FOLDS = 5
CROSS_FITTED = "cross_fitted"  # the ``counted`` of a count made with cross-fitting


def group_folds(groups: Sequence[str], flags: np.ndarray, folds: int, seed: int) -> np.ndarray:
    """Give each image a part, whole groups together.

    Args:
        groups: the group of each image.
        flags: whether each image is on the flagged side.
        folds: how many parts.
        seed: the seed of the order of the groups.

    Returns:
        The part of each image, 0 to ``folds - 1``.
    """
    names, member = np.unique(np.asarray(groups, dtype=str), return_inverse=True)
    flagged = np.bincount(member, weights=flags, minlength=len(names)) > 0
    order = np.random.default_rng(seed).permutation(len(names))
    order = np.concatenate([order[flagged[order]], order[~flagged[order]]])
    part = np.empty(len(names), dtype=np.int64)
    part[order] = np.arange(len(names)) % folds
    return part[member]


def image_folds(flags: np.ndarray, folds: int, seed: int) -> np.ndarray:
    """Give each image a part, one by one, each side spread evenly.

    Args:
        flags: whether each image is on the flagged side.
        folds: how many parts.
        seed: the seed of the order of the images.

    Returns:
        The part of each image, 0 to ``folds - 1``.
    """
    generator = np.random.default_rng(seed)
    part = np.empty(flags.size, dtype=np.int64)
    start = 0
    for side in (True, False):
        rows = generator.permutation(np.flatnonzero(flags == side))
        part[rows] = (np.arange(rows.size) + start) % folds
        start += rows.size
    return part


def both_sides(part: np.ndarray, flags: np.ndarray, folds: int) -> bool:
    """Say whether every training part (all parts but one) holds both sides.

    Args:
        part: the part of each image.
        flags: whether each image is on the flagged side.
        folds: how many parts.

    Returns:
        True when leaving out any one part still leaves a flagged and an unflagged image.
    """
    for held in range(folds):
        rest = flags[part != held]
        if not rest.any() or rest.all():
            return False
    return True


def split(
    groups: Sequence[str], flags: Sequence[bool] | np.ndarray, folds: int = FOLDS, seed: int = SEED
) -> np.ndarray:
    """Split the images kept to measure into the parts of the cross-fitting.

    Args:
        groups: the group of each image, kept whole when possible.
        flags: whether each image is on the flagged side (a defect image, a right answer).
        folds: how many parts.
        seed: the seed of the split.

    Returns:
        The part of each image, 0 to ``folds - 1``: by whole groups, or image by image when the groups cannot
        give every training part both sides.
    """
    marks = np.asarray(flags, dtype=bool)
    part = group_folds(groups, marks, folds, seed)
    return part if both_sides(part, marks, folds) else image_folds(marks, folds, seed)
