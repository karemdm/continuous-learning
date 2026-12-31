"""Split the examples of a fine-tuning into training and validation, by class and by near-duplicate group.

The validation decides the best epoch and calibrates the levels, so it must not see copies of the training
images: a group (``data/groups.measure_groups``: a near-duplicate group joined with the frames of its videos;
an image without a group is its own group) goes whole to one side. The split is stratified: every class with
two groups or more sends about ``share`` of its images to the validation (at least one group) and keeps at
least one image for training; a class with a single group stays in training. A group whose images have several
classes counts for its most frequent class (ties: the smallest class id) and goes to the validation only if
every class it holds keeps an image for training. The groups of each class are put in an order drawn from
``seed``, so the same examples, groups and seed always give the same split, and the seed goes into the model
card.

With too few videos to keep each one whole, a video is cut into segments with a gap of frames between two of
them (``data/video_segments.py``): a segment is a group like any other; a gap never goes to the validation,
and stays out of the training when a segment next to it is in the validation, so a frame that validates is
never next to a frame that trains.
"""

from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from continuous_learning.core.storage import JsonObject
from continuous_learning.projects.image_records import gap_sides, is_gap_group


@dataclass(frozen=True)
class Split:
    """Training and validation images of a fine-tuning.

    Attributes:
        train: image ids for training, in a stable order.
        validation: image ids for validation, in a stable order.
        seed: the seed of the order of the groups.
        share: the share of each class asked for the validation.
    """

    train: list[str]
    validation: list[str]
    seed: int
    share: float

    def describe(self, support: Mapping[str, str], groups: Mapping[str, str]) -> JsonObject:
        """Summarise the split for the model card.

        Args:
            support: image id to class id (the examples).
            groups: image id to group id.

        Returns:
            ``{seed, share, train, validation, per_class: {class: {train, validation}}, groups: {train,
            validation}}``.
        """
        per_class: dict[str, dict[str, int]] = {}
        for side, ids in (("train", self.train), ("validation", self.validation)):
            for image_id in ids:
                counts = per_class.setdefault(support[image_id], {"train": 0, "validation": 0})
                counts[side] += 1
        return {
            "seed": self.seed,
            "share": self.share,
            "train": len(self.train),
            "validation": len(self.validation),
            "per_class": dict(sorted(per_class.items())),
            "groups": {
                "train": len({groups.get(image_id, image_id) for image_id in self.train}),
                "validation": len({groups.get(image_id, image_id) for image_id in self.validation}),
            },
        }


def group_members(support: Mapping[str, str], groups: Mapping[str, str]) -> dict[str, list[str]]:
    """Gather the examples of each near-duplicate group.

    Args:
        support: image id to class id.
        groups: image id to group id.

    Returns:
        Group id to its image ids, both sorted.
    """
    members: dict[str, list[str]] = defaultdict(list)
    for image_id in sorted(support):
        members[groups.get(image_id, image_id)].append(image_id)
    return dict(sorted(members.items()))


def main_class(ids: list[str], support: Mapping[str, str]) -> str:
    """Give the class a group counts for.

    Args:
        ids: the images of the group.
        support: image id to class id.

    Returns:
        Its most frequent class (ties: the smallest id).
    """
    counts = Counter(support[image_id] for image_id in ids)
    return min(counts, key=lambda name: (-counts[name], name))


def split_support(support: Mapping[str, str], groups: Mapping[str, str], share: float, seed: int) -> Split:
    """Split the examples into training and validation, stratified by class, whole groups on one side.

    Args:
        support: image id to class id.
        groups: image id to near-duplicate group id (images without one are their own group).
        share: the share of each class for the validation, between 0 and 1.
        seed: the seed of the order of the groups.

    Returns:
        The split; the frames of a gap of a video next to a segment in the validation are in neither part.

    Raises:
        ValueError: if ``share`` is not between 0 and 1.
    """
    if not 0.0 < share < 1.0:
        raise ValueError("the validation share must be between 0 and 1")
    members = group_members(support, groups)
    by_class: dict[str, list[str]] = defaultdict(list)
    for group_id, ids in members.items():
        if not is_gap_group(group_id):
            by_class[main_class(ids, support)].append(group_id)
    rng = np.random.default_rng(seed)
    validation_groups: set[str] = set()
    # the images of each class still in training (a gap may leave it, so it is not counted)
    left = Counter(
        support[image_id]
        for group_id, ids in members.items()
        if not is_gap_group(group_id)
        for image_id in ids
    )
    for name in sorted(by_class):
        group_ids = by_class[name]
        total = sum(len(members[group_id]) for group_id in group_ids)
        if len(group_ids) < 2:
            continue
        target = max(1, int(round(share * total)))
        taken = 0
        for position in rng.permutation(len(group_ids)):
            group_id = group_ids[int(position)]
            size = len(members[group_id])
            inside = Counter(support[image_id] for image_id in members[group_id])
            if taken < target and all(left[label] > count for label, count in inside.items()):
                validation_groups.add(group_id)
                left.subtract(inside)
                taken += size
    train = [
        image_id
        for group_id, ids in members.items()
        if group_id not in validation_groups and not _next_to(group_id, validation_groups)
        for image_id in ids
    ]
    validation = [image_id for group_id in sorted(validation_groups) for image_id in members[group_id]]
    return Split(sorted(train), sorted(validation), seed, share)


def _next_to(group_id: str, validation_groups: set[str]) -> bool:
    """Tell whether a group is a gap of a video next to a segment in the validation.

    Args:
        group_id: a group id.
        validation_groups: the groups in the validation.

    Returns:
        True for a gap with a segment on either side in the validation.
    """
    return is_gap_group(group_id) and any(side in validation_groups for side in gap_sides(group_id))
