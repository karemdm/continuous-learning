"""Near-duplicate groups of a project, from its cached embeddings (NumPy only).

Two images are near-duplicates when the cosine of their embeddings is at least the threshold; a **group** is a
connected component of that relation (if A is like B and B is like C, all three are one group, even when A and
C are further apart). Every image with an embedding belongs to exactly one group; most groups have one image.

Groups keep evaluation honest: the labelled import spreads its examples over groups (``reference_split.py``),
and the leakage rules of the evaluation keep the examples and the images that measure in different groups: an
image kept to measure whose group holds an example of a version is left out of its measure
(``near_examples``). They replace the import folder, which is useless as a group when the folders of a dataset
are its classes.

**Threshold.** ``DEFAULT_THRESHOLD`` (0.95) is a cosine of L2-normalised DINOv2 ViT-S/14 CLS embeddings at
224 px, chosen on a real dataset of 1,344 surface-defect images (Magnetic Tile, see
``docs/models/evaluation.md``): at 0.95 the largest group has 24 images; at 0.94 it has 73, at 0.93 255 and at
0.92 461, because images of a plain texture start to chain into one group. A lower threshold would catch more
copies of the same scene under another lighting, but at the price of groups so large that the draw could no
longer spread over them. Another backbone or size may need another value (``threshold`` of the embed job).
A component whose embeddings do not suit this threshold does not group at all (``near_duplicates`` false in
its file): SigLIP 2 vectors are so close to each other that 0.95 joins almost every image of that dataset.

Stored per project in ``<project>/groups.json``::

    {"format_version": 1, "extractor_fp": "...", "threshold": 0.95, "at": "...",
     "groups": {"<image id>": "<group id>"}}

A group id is the smallest image id of the group, so it does not depend on the order of the images and stays
the same when the same images are grouped again.
"""

from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from continuous_learning.core.errors_projects import DamagedFile
from continuous_learning.core.storage import read_json, utc_now, write_json
from continuous_learning.labeling.classes.label_index import LabelEntry

FORMAT_VERSION = 1
GROUPS_FILE = "groups.json"
# a group of near-copies is named this and an image id; other groups are a folder path or an upload name
NEAR_PREFIX = "near:"
DEFAULT_THRESHOLD = 0.95
MIN_THRESHOLD = 0.5
MAX_THRESHOLD = 1.0
BLOCK = 1024  # rows of the similarity matrix computed at a time (memory: BLOCK x n float32)


@dataclass(frozen=True)
class Groups:
    """The near-duplicate groups of a project.

    Attributes:
        extractor_fp: the extractor whose embeddings were compared.
        threshold: the cosine threshold.
        at: when they were computed (ISO 8601 UTC).
        by_image: the group id of each image.
    """

    extractor_fp: str
    threshold: float
    at: str
    by_image: dict[str, str]

    def without(self, hidden: Collection[str]) -> "Groups":
        """Leave out some images (the excluded ones), so they count in no group.

        Args:
            hidden: the image ids to leave out.

        Returns:
            The groups of the other images; a group id stays the smallest id of its original group.
        """
        if not hidden:
            return self
        left = {key: group for key, group in self.by_image.items() if key not in hidden}
        return Groups(self.extractor_fp, self.threshold, self.at, left)

    def summary(self) -> dict[str, int | float | str]:
        """Count the groups.

        Returns:
            ``images``, ``groups``, ``largest`` (images in the biggest group), ``singletons`` (groups of one
            image), ``in_groups`` (images that share their group with another), ``threshold`` and
            ``extractor_fp``.
        """
        sizes: dict[str, int] = {}
        for group in self.by_image.values():
            sizes[group] = sizes.get(group, 0) + 1
        singletons = sum(1 for size in sizes.values() if size == 1)
        return {
            "images": len(self.by_image),
            "groups": len(sizes),
            "largest": max(sizes.values(), default=0),
            "singletons": singletons,
            "in_groups": len(self.by_image) - singletons,
            "threshold": self.threshold,
            "extractor_fp": self.extractor_fp,
        }


def _find(parent: list[int], item: int) -> int:
    """Find the root of an item in a union-find forest, halving the path on the way.

    Args:
        parent: the parent of each item.
        item: the item.

    Returns:
        Its root.
    """
    while parent[item] != item:
        parent[item] = parent[parent[item]]
        item = parent[item]
    return item


def near_duplicate_groups(
    ids: Sequence[str], vectors: np.ndarray, threshold: float = DEFAULT_THRESHOLD, block: int = BLOCK
) -> dict[str, str]:
    """Group images whose embeddings have a cosine of at least ``threshold`` (connected components).

    Args:
        ids: the image ids, one per row.
        vectors: float32 (n, dim), L2-normalised rows (so the dot product is the cosine).
        threshold: the cosine at or above which two images are near-duplicates.
        block: rows compared at a time.

    Returns:
        The group id of each image: the smallest image id of its group.

    Raises:
        ValueError: if the shapes do not match.
    """
    count = len(ids)
    if vectors.shape[0] != count:
        raise ValueError(f"{vectors.shape[0]} vectors for {count} ids")
    parent = list(range(count))
    matrix = np.asarray(vectors, dtype=np.float32)
    for start in range(0, count, block):
        similarity = matrix[start : start + block] @ matrix.T
        rows, columns = np.nonzero(similarity >= threshold)
        for row, column in zip(rows.tolist(), columns.tolist(), strict=True):
            first, second = _find(parent, start + row), _find(parent, column)
            if first != second:
                parent[max(first, second)] = min(first, second)
    members: dict[int, list[str]] = {}
    for index, image_id in enumerate(ids):
        members.setdefault(_find(parent, index), []).append(image_id)
    return {image_id: min(group) for group in members.values() for image_id in group}


def near_examples(ids: Iterable[str], examples: Iterable[str], by_image: Mapping[str, str]) -> set[str]:
    """Find the images that share a near-duplicate group with an example (the leakage rule of the evaluation).

    An image kept to measure in the group of an image a version learned from is nearly a copy of its example:
    measuring on it grades the version on what it was shown. An image without a group (not embedded, or no
    groups yet) is its own group, so it shares it with nobody. An example itself is always near: an image kept
    to measure after the version learned from it is the very picture it was shown.

    Args:
        ids: the images to check (the ones kept to measure).
        examples: the images the version learned from.
        by_image: the near-duplicate group of each image.

    Returns:
        The ids of ``ids`` that are an example or whose group holds one.
    """
    learned = set(examples)
    taken = {by_image[image_id] for image_id in learned if image_id in by_image}
    return {
        image_id
        for image_id in ids
        if image_id in learned or (image_id in by_image and by_image[image_id] in taken)
    }


def kept_apart(
    entries: Mapping[str, LabelEntry | None], examples: Iterable[str], by_image: Mapping[str, str]
) -> tuple[dict[str, LabelEntry | None], int]:
    """Leave out of a measure the images kept to measure that are nearly the same as an example.

    Args:
        entries: image id to label index entry.
        examples: the images the version (or the versions compared) learned from.
        by_image: the near-duplicate group of each image.

    Returns:
        The entries without those images (in the same order), and how many were left out.
    """
    measuring = [image_id for image_id, entry in entries.items() if entry is not None and entry.in_evaluation]
    near = near_examples(measuring, examples, by_image)
    return {image_id: entry for image_id, entry in entries.items() if image_id not in near}, len(near)


def save_groups(
    project_dir: Path, extractor_fp: str, threshold: float, by_image: Mapping[str, str]
) -> Groups:
    """Write the groups of a project.

    Args:
        project_dir: the project folder.
        extractor_fp: the extractor whose embeddings were compared.
        threshold: the cosine threshold.
        by_image: the group id of each image.

    Returns:
        The groups written.
    """
    groups = Groups(extractor_fp, float(threshold), utc_now(), dict(sorted(by_image.items())))
    write_json(
        project_dir / GROUPS_FILE,
        {
            "format_version": FORMAT_VERSION,
            "extractor_fp": groups.extractor_fp,
            "threshold": groups.threshold,
            "at": groups.at,
            "groups": groups.by_image,
        },
    )
    return groups


def load_groups(project_dir: Path) -> Groups | None:
    """Read the groups of a project.

    Args:
        project_dir: the project folder.

    Returns:
        The groups, or None when they were never computed.

    Raises:
        DamagedFile: if the file cannot be read or has not the expected shape.
        UnsupportedFormatVersion: if it is newer than this version understands.
    """
    path = project_dir / GROUPS_FILE
    if not path.exists():
        return None
    data = read_json(path, FORMAT_VERSION)
    try:
        by_image = {str(key): str(value) for key, value in data["groups"].items()}
        return Groups(str(data["extractor_fp"]), float(data["threshold"]), str(data.get("at", "")), by_image)
    except (KeyError, TypeError, ValueError, AttributeError) as error:
        raise DamagedFile(path) from error
