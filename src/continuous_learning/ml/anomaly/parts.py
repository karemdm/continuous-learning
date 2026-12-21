"""The parts of an image of the bank: what is left out with each Normal image when its score is measured."""

from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

from continuous_learning.labeling.classes.label_index import LabelEntry
from continuous_learning.ml.anomaly.anomaly import (
    MIN_NORMAL,
)
from continuous_learning.ml.versions.models import version_card
from continuous_learning.projects.image_records import ImageRecord

BY_PART = "part"  # how the leave-one-out scores were made: what was left out with each Normal image


BY_NEAR_DUPLICATE = "near_duplicate"


BY_IMAGE = "image"


def folders_are_parts(folders: Sequence[str]) -> bool:
    """Tell whether the import folders of the Normal images look like physical parts, not like classes.

    A dataset kept one folder per part (``kos01/Part0.jpg`` ... ``kos01/Part7.jpg``) spreads its Normal images
    over many folders; one kept one folder per class puts them all in one (``MT_Free``). Folders count as
    parts when the Normal images come from at least ``MIN_NORMAL`` folders and no folder holds half of them,
    so that leaving a folder out still leaves most of the bank.

    Args:
        folders: the import folder of each Normal image.

    Returns:
        True when the folders are parts.
    """
    counts = Counter(folders)
    return len(counts) >= MIN_NORMAL and max(counts.values()) * 2 < len(folders)


def root_of(parent: dict[str, str], item: str) -> str:
    """Find the representative of an item in a union-find forest, halving the path on the way.

    Args:
        parent: item to its parent (a root is its own parent).
        item: the item.

    Returns:
        Its root.
    """
    while parent[item] != item:
        parent[item] = parent[parent[item]]
        item = parent[item]
    return item


def joined(ids: Sequence[str], keys: Sequence[Mapping[str, str]]) -> dict[str, str]:
    """Join the images that share a value of any key (connected components), named by their smallest id.

    Args:
        ids: the images.
        keys: maps of image id to a value; an image missing from a map shares nothing through it.

    Returns:
        Image id to the smallest id of its component.
    """
    parent = {image_id: image_id for image_id in ids}
    for key in keys:
        first: dict[str, str] = {}
        for image_id in ids:
            value = key.get(image_id)
            if value is None:
                continue
            if value in first:
                a, b = root_of(parent, first[value]), root_of(parent, image_id)
                parent[max(a, b)] = min(a, b)
            else:
                first[value] = image_id
    return {image_id: root_of(parent, image_id) for image_id in ids}


def leave_out_groups(
    ids: Sequence[str], folders: Mapping[str, str], near: Mapping[str, str]
) -> tuple[dict[str, str], str]:
    """Give what is left out with each Normal image when it is scored against the others.

    The whole physical part: the images of its import folder when the folders are parts
    (``folders_are_parts``), joined with its near-duplicates. When that leaves a single group (nothing to
    compare with), the near-duplicates alone; then the image alone.

    Args:
        ids: the Normal images.
        folders: the import folder of each.
        near: the near-duplicate group of each (``data/groups.py``); an image without one is its own group.

    Returns:
        Image id to its group, and how it was made: ``part``, ``near_duplicate`` or ``image``.
    """
    choices: list[tuple[str, list[Mapping[str, str]]]] = []
    if folders_are_parts([folders.get(image_id, "") for image_id in ids]):
        choices.append((BY_PART, [folders, near]))
    choices.append((BY_NEAR_DUPLICATE, [near]))
    for name, keys in choices:
        groups = joined(ids, keys)
        if len(set(groups.values())) >= 2:
            return groups, name
    return {image_id: image_id for image_id in ids}, BY_IMAGE


def part_groups(
    ids: Sequence[str], folders: Mapping[str, str], near: Mapping[str, str], by_part: bool
) -> dict[str, str]:
    """Give the physical part of each image kept to measure, the group its resampling keeps whole.

    The same rule as ``leave_out_groups``: when the scores were made leaving out whole parts (the import
    folders are parts) an image belongs to its import folder joined with its near-duplicates; else to its
    near-duplicates alone (an image without a group is its own).

    Args:
        ids: the images.
        folders: the import folder of each.
        near: the near-duplicate group of each (``data/groups.py``).
        by_part: whether the import folders are the parts (``left_out`` of the card is ``part``).

    Returns:
        Image id to its group.
    """
    if by_part:
        return joined(ids, [folders, near])
    return {image_id: near.get(image_id, image_id) for image_id in ids}


def parts_were_used(project_dir: Path, annotation_type: str, numbers: Sequence[int]) -> bool:
    """Tell whether a version left out whole parts (the import folders) when it scored the Normal images.

    Args:
        project_dir: the project folder.
        annotation_type: the annotation type.
        numbers: the versions.

    Returns:
        True when the bank of one of them was left out by ``part``.

    Raises:
        ModelNotFound: if a version does not exist.
    """
    return any(
        version_card(project_dir, annotation_type, number).get("bank", {}).get("left_out") == BY_PART
        for number in numbers
    )


def measured_parts(
    project_dir: Path,
    annotation_type: str,
    numbers: Sequence[int],
    entries: Mapping[str, LabelEntry | None],
    records: Mapping[str, ImageRecord],
    near: Mapping[str, str],
) -> dict[str, str]:
    """Give the part of each image kept to measure, for versions of an anomaly type (``part_groups``).

    Args:
        project_dir: the project folder.
        annotation_type: the annotation type.
        numbers: the versions measured.
        entries: the label index entry of each image (None for an image without one).
        records: the image records of the project (their import folder is ``group``).
        near: the near-duplicate group of each image.

    Returns:
        Image id to its group, for the images kept to measure.

    Raises:
        ModelNotFound: if a version does not exist.
    """
    ids = [image_id for image_id, entry in entries.items() if entry is not None and entry.in_evaluation]
    folders = {image_id: record.group for image_id, record in records.items()}
    return part_groups(ids, folders, near, parts_were_used(project_dir, annotation_type, numbers))
