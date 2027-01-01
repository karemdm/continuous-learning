"""Split the examples of a fine-tuning into training and validation, by class and by near-duplicate group.

The validation decides the best epoch and calibrates the levels, so it must not see copies of the training
images: a group (``data/groups.measure_groups``: a near-duplicate group joined with the frames of its videos;
an image without a group is its own group) goes whole to one side. The split is the one of an export
(``data/export/split.split_images``) with a validation share and no test: stratified by every class an image
holds (all the classes of its boxes or objects, not only the most frequent one), the rarest class placed
first, each group into the side that still wants the most of it. So a large group (a whole video) goes to the
validation only while the validation still wants that many images of its class, and every class with enough
images gets one in the validation. Every class keeps at least one image for training: a group is moved back
to training when the validation holds every image of one of its classes. The order of the groups comes from
``seed``, so the same examples, groups and seed always give the same split, and the seed goes into the model
card.

With too few videos to keep each one whole, a video is cut into segments with a gap of frames between two of
them (``data/video_segments.py``): a segment is a group like any other; a gap never goes to the validation,
and stays out of the training when a segment next to it is in the validation, so a frame that validates is
never next to a frame that trains.
"""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from continuous_learning.core.storage import JsonObject
from continuous_learning.data.export.split import (
    NO_OBJECT,
    SHARE_TOTAL,
    TRAIN,
    VAL,
    SplitImage,
    SplitOptions,
    split_images,
)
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

    def describe(self, classes: Mapping[str, Sequence[str]], groups: Mapping[str, str]) -> JsonObject:
        """Summarise the split for the model card.

        Args:
            classes: image id to the classes it holds (the examples).
            groups: image id to group id.

        Returns:
            ``{seed, share, train, validation, per_class: {class: {train, validation}}, groups: {train,
            validation}}``; an image counts once for each class it holds, an image without one for
            ``NO_OBJECT``.
        """
        per_class: dict[str, dict[str, int]] = {}
        for side, ids in (("train", self.train), ("validation", self.validation)):
            for image_id in ids:
                for name in classes[image_id] or (NO_OBJECT,):
                    counts = per_class.setdefault(name, {"train": 0, "validation": 0})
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


def one_class(support: Mapping[str, str]) -> dict[str, tuple[str, ...]]:
    """Give the classes of the examples of a classification, where an image holds one class.

    Args:
        support: image id to class id.

    Returns:
        Image id to its class alone, as ``split_support`` and ``Split.describe`` read it.
    """
    return {image_id: (name,) for image_id, name in support.items()}


def split_support(
    classes: Mapping[str, Sequence[str]], groups: Mapping[str, str], share: float, seed: int
) -> Split:
    """Split the examples into training and validation, stratified by class, whole groups on one side.

    Args:
        classes: image id to the classes it holds (one for a classification, those of its boxes or objects
            otherwise; none for an image with no object).
        groups: image id to group id (images without one are their own group).
        share: the share of each class for the validation, between 0 and 1.
        seed: the seed of the order of the groups.

    Returns:
        The split; the frames of a gap of a video next to a segment in the validation are in neither part.

    Raises:
        ValueError: if ``share`` is not between 0 and 1.
    """
    if not 0.0 < share < 1.0:
        raise ValueError("the validation share must be between 0 and 1")
    percent = min(SHARE_TOTAL - 1, max(1, round(share * SHARE_TOTAL)))
    items = [
        SplitImage(image_id, tuple(sorted(set(classes[image_id]))), image_id, groups.get(image_id))
        for image_id in sorted(classes)
        if not is_gap_group(groups.get(image_id, image_id))
    ]
    parts = split_images(items, SplitOptions((SHARE_TOTAL - percent, percent, 0), seed)).parts
    validation = keep_each_class(items, set(parts[VAL]), set(parts[TRAIN]), groups)
    validating = {groups.get(image_id, image_id) for image_id in validation}
    train = [
        image_id
        for image_id in classes
        if image_id not in validation and not _next_to(groups.get(image_id, image_id), validating)
    ]
    return Split(sorted(train), sorted(validation), seed, share)


def keep_each_class(
    items: Sequence[SplitImage], validation: set[str], train: set[str], groups: Mapping[str, str]
) -> set[str]:
    """Move groups back to training until every class keeps a training image.

    Args:
        items: the images that were split.
        validation: the images in the validation.
        train: the images in training.
        groups: image id to group id.

    Returns:
        The images left in the validation: for each class with no image in training (by class id), the
        smallest group of the validation holding it (the smallest group id on a tie) goes back to training.
    """
    members: dict[str, list[SplitImage]] = defaultdict(list)
    for item in items:
        if item.image_id in validation:
            members[groups.get(item.image_id, item.image_id)].append(item)
    trained = {name for item in items if item.image_id in train for name in item.classes}
    for name in sorted({name for item in items for name in item.classes} - trained):
        if name in trained:
            continue
        holding = [group for group, inside in members.items() if any(name in item.classes for item in inside)]
        back = min(holding, key=lambda group: (len(members[group]), group))
        trained.update(name for item in members.pop(back) for name in item.classes)
    return {item.image_id for inside in members.values() for item in inside}


def _next_to(group_id: str, validation_groups: set[str]) -> bool:
    """Tell whether a group is a gap of a video next to a segment in the validation.

    Args:
        group_id: a group id.
        validation_groups: the groups in the validation.

    Returns:
        True for a gap with a segment on either side in the validation.
    """
    return is_gap_group(group_id) and any(side in validation_groups for side in gap_sides(group_id))
