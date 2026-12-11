"""Duplicate and similar groups of a project, from the stored embeddings (NumPy only, no model).

- **Duplicates**: the near-duplicate groups of ``ml/core/groups.py`` (cosine at or above its threshold, 0.95
  by default) that hold at least two images.
- **Similar**: a lower band for review only, ``SIMILAR_THRESHOLD`` (0.90) up to the duplicate threshold. The
  images at or above 0.90 are joined in connected components, and a component is listed when it joins at least
  two duplicate groups (images that are alike, but not copies). A component of more than ``MAX_SIMILAR_GROUP``
  images is a texture chaining together, not a finding: it is counted as skipped and not listed. Nothing here
  counts as a leak without a person's choice.
"""

from collections.abc import Mapping, Sequence

import numpy as np

from continuous_learning.ml.core.groups import near_duplicate_groups

SIMILAR_THRESHOLD = 0.90
MAX_SIMILAR_GROUP = 50


def members_of(by_image: Mapping[str, str]) -> dict[str, list[str]]:
    """Collect the images of each group.

    Args:
        by_image: the group id of each image.

    Returns:
        The images of each group id, in the order of ``by_image``.
    """
    members: dict[str, list[str]] = {}
    for image_id, group in by_image.items():
        members.setdefault(group, []).append(image_id)
    return members


def duplicate_groups(by_image: Mapping[str, str]) -> list[list[str]]:
    """List the groups with at least two images.

    Args:
        by_image: the group id of each image.

    Returns:
        The images of each group, sorted, the groups by their id.
    """
    members = members_of(by_image)
    return [sorted(members[group]) for group in sorted(members) if len(members[group]) > 1]


def similar_groups(
    ids: Sequence[str],
    vectors: np.ndarray,
    by_image: Mapping[str, str],
    threshold: float = SIMILAR_THRESHOLD,
    max_size: int = MAX_SIMILAR_GROUP,
) -> tuple[list[list[str]], int]:
    """List the groups of images that are alike without being copies.

    Args:
        ids: the image ids, one per row.
        vectors: float32 (n, dim), L2-normalised rows.
        by_image: the duplicate group of each image.
        threshold: the lower cosine of the band.
        max_size: the most images a listed group may have.

    Returns:
        The images of each group (sorted) and how many groups were skipped for being larger than ``max_size``.
    """
    wide = members_of(near_duplicate_groups(ids, vectors, threshold)) if ids else {}
    found: list[list[str]] = []
    skipped = 0
    for group in sorted(wide):
        images = sorted(wide[group])
        if len({by_image.get(image_id, image_id) for image_id in images}) < 2:
            continue
        if len(images) > max_size:
            skipped += 1
            continue
        found.append(images)
    return found, skipped
