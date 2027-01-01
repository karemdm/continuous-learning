"""Near-duplicate groups of a project, from its cached embeddings (NumPy only).

Two images are near-duplicates when the cosine of their embeddings is at least the threshold; a **group**
holds images that are near-duplicates two by two (if A is like B and B is like C, C joins the group of A and B
only when it is also like A): a chain of images, each a little like the next, is not one group of copies.
Every image with an embedding belongs to exactly one group; most groups have one image.

Groups keep evaluation honest: the labelled import spreads its examples over groups (``reference_split.py``),
and the leakage rules of the evaluation keep the examples and the images that measure in different groups: an
image kept to measure whose group holds an example of a version is left out of its measure
(``near_examples``). They replace the import folder, which is useless as a group when the folders of a dataset
are its classes.

**Threshold.** ``DEFAULT_THRESHOLD`` (0.95) is a cosine of L2-normalised DINOv2 ViT-S/14 CLS embeddings at
224 px, chosen on a real dataset of 1,344 surface-defect images (Magnetic Tile, see
``docs/models/evaluation.md``): at 0.95 the largest group has 5 images and 4 groups mix two classes; at 0.92
22 groups mix classes, because images of a plain texture are alike enough to look like copies of each other.
Another backbone or size may need another value (``threshold`` of the embed job).
A component whose embeddings do not suit this threshold does not group at all (``near_duplicates`` false in
its file): SigLIP 2 vectors are so close to each other that 0.95 joins almost every image of that dataset.

**Frames of a video.** The frames imported from one video carry the group ``video:<id>``
(``data/importing/video_ingest.py``); they are much alike without all being near-copies of each other, so the
near-duplicate groups split them. Whatever decides what teaches and what measures (the images kept to measure,
the validation of a fine-tuning, the leakage rule, the export split) reads ``measure_groups``: the
near-duplicate groups joined with the videos, so every frame of a video stays on one side. With too few videos
to keep each one whole, a video is cut into segments with a gap of frames between two of them that neither
teaches nor measures (``data/video_segments.py``): a frame next to an example across a gap is left out of a
measure.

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
from continuous_learning.core.union_find import root_of
from continuous_learning.data.video_segments import is_cut, segment_videos, video_frames
from continuous_learning.labeling.classes.label_index import LabelEntry
from continuous_learning.projects.image_records import (
    GAP_MARK,
    SEGMENT_MARK,
    gap_sides,
    is_gap_group,
    is_video_group,
)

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


def _components(vectors: np.ndarray, threshold: float, block: int) -> list[list[int]]:
    """Find the connected components of the relation "cosine at least ``threshold``".

    Args:
        vectors: float32 (n, dim), L2-normalised rows.
        threshold: the cosine at or above which two images are joined.
        block: rows compared at a time.

    Returns:
        The row indexes of each component.
    """
    count = len(vectors)
    parent = list(range(count))
    for start in range(0, count, block):
        similarity = vectors[start : start + block] @ vectors.T
        rows, columns = np.nonzero(similarity >= threshold)
        for row, column in zip(rows.tolist(), columns.tolist(), strict=True):
            first, second = root_of(parent, start + row), root_of(parent, column)
            if first != second:
                parent[max(first, second)] = min(first, second)
    members: dict[int, list[int]] = {}
    for index in range(count):
        members.setdefault(root_of(parent, index), []).append(index)
    return list(members.values())


def _checked(ids: Sequence[str], vectors: np.ndarray) -> np.ndarray:
    """Check that there is one vector per id.

    Args:
        ids: the image ids, one per row.
        vectors: the rows.

    Returns:
        The rows as float32.

    Raises:
        ValueError: if the shapes do not match.
    """
    if vectors.shape[0] != len(ids):
        raise ValueError(f"{vectors.shape[0]} vectors for {len(ids)} ids")
    return np.asarray(vectors, dtype=np.float32)


def connected_groups(
    ids: Sequence[str], vectors: np.ndarray, threshold: float, block: int = BLOCK
) -> dict[str, str]:
    """Join images whose embeddings have a cosine of at least ``threshold``, and so on along any chain.

    If A is like B and B is like C, all three are one group, even when A and C are further apart: a wide net,
    for images that are alike without being copies (``ml/curation/duplicates.py``), never for copies.

    Args:
        ids: the image ids, one per row.
        vectors: float32 (n, dim), L2-normalised rows (so the dot product is the cosine).
        threshold: the cosine at or above which two images are joined.
        block: rows compared at a time.

    Returns:
        The group id of each image: the smallest image id of its group.

    Raises:
        ValueError: if the shapes do not match.
    """
    by_image: dict[str, str] = {}
    for indexes in _components(_checked(ids, vectors), threshold, block):
        members = [ids[index] for index in indexes]
        by_image.update(dict.fromkeys(members, min(members)))
    return by_image


def near_duplicate_groups(
    ids: Sequence[str], vectors: np.ndarray, threshold: float = DEFAULT_THRESHOLD, block: int = BLOCK
) -> dict[str, str]:
    """Group images whose embeddings have a cosine of at least ``threshold`` with every image of their group.

    The connected components of the relation are found first, then each one is split into groups whose images
    are all alike two by two (``_split_component``), so a chain of images, each like the next, does not join
    two images that are not alike.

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
    matrix = _checked(ids, vectors)
    by_image: dict[str, str] = {}
    for indexes in _components(matrix, threshold, block):
        ordered = sorted(indexes, key=ids.__getitem__)
        for group in _split_component(matrix[ordered], threshold, block):
            members = [ids[ordered[index]] for index in group]
            by_image.update(dict.fromkeys(members, members[0]))
    return by_image


def _split_component(vectors: np.ndarray, threshold: float, block: int) -> list[list[int]]:
    """Split a connected component into groups whose images are all alike two by two.

    Each image, in the order given (by id), joins the first group where it is alike every image, else starts a
    group; so the result does not depend on the order of the images in the project, and the first image of a
    group is its smallest id.

    Args:
        vectors: float32 (m, dim), the L2-normalised rows of the component.
        threshold: the cosine at or above which two images are near-duplicates.
        block: rows compared at a time.

    Returns:
        The row indexes of each group, in order.
    """
    count = len(vectors)
    if count <= 2:  # two images joined by the relation are alike, by construction
        return [list(range(count))]
    label = np.full(count, -1, dtype=np.int64)  # the group of each image placed so far
    sizes: list[int] = []
    for start in range(0, count, block):
        alike = vectors[start : start + block] @ vectors.T >= threshold
        for row in range(alike.shape[0]):
            index = start + row
            placed = label[:index][alike[row, :index]]  # the groups of the earlier images it is alike
            counts = np.bincount(placed, minlength=len(sizes))
            fits = np.flatnonzero(counts == np.asarray(sizes, dtype=np.int64))  # alike all of the group
            if fits.size:
                label[index] = fits[0]
                sizes[int(fits[0])] += 1
            else:
                label[index] = len(sizes)
                sizes.append(1)
    groups: list[list[int]] = [[] for _ in sizes]
    for index, group in enumerate(label.tolist()):
        groups[group].append(index)
    return groups


def near_examples(ids: Iterable[str], examples: Iterable[str], by_image: Mapping[str, str]) -> set[str]:
    """Find the images that share a near-duplicate group with an example (the leakage rule of the evaluation).

    An image kept to measure in the group of an image a version learned from is nearly a copy of its example:
    measuring on it grades the version on what it was shown. An image without a group (not embedded, or no
    groups yet) is its own group, so it shares it with nobody. An example itself is always near: an image kept
    to measure after the version learned from it is the very picture it was shown. In a video cut into
    segments (``data/video_segments.py``), an image in a gap is near when a segment beside it holds an
    example, and an image in a segment is near when a gap beside it holds one.

    Args:
        ids: the images to check (the ones kept to measure).
        examples: the images the version learned from.
        by_image: the near-duplicate group of each image.

    Returns:
        The ids of ``ids`` that are an example, whose group holds one or is beside a gap or a segment that
        holds one.
    """
    learned = set(examples)
    taken = {by_image[image_id] for image_id in learned if image_id in by_image}
    beside = {side for group in taken if is_gap_group(group) for side in gap_sides(group)}
    return {
        image_id
        for image_id in ids
        if image_id in learned or (image_id in by_image and _beside(by_image[image_id], taken, beside))
    }


def _beside(group: str, taken: set[str], beside: set[str]) -> bool:
    """Tell whether a group holds an example or, in a cut video, is next to one across a gap.

    Args:
        group: the group of an image kept to measure.
        taken: the groups that hold an example.
        beside: the segments beside a gap that holds an example.

    Returns:
        True for a group in ``taken`` or in ``beside``, or a gap with a segment beside it in ``taken``.
    """
    if group in taken or group in beside:
        return True
    return is_gap_group(group) and any(side in taken for side in gap_sides(group))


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


def with_videos(near: Mapping[str, str], videos: Mapping[str, str]) -> dict[str, str]:
    """Join the near-duplicate groups with the videos the images were taken from.

    Two images are in one group when they are in one near-duplicate group or come from one video, and so on
    along any chain (a near-copy of a frame of two videos joins both videos). The frames of a video cut into
    segments keep their segment or their gap: consecutive frames are near-copies of each other, so joining
    them would make the video one group again. A near-duplicate group still joins a segment (or a gap) with
    the images outside its video: a still image or a frame of another video that is a near-copy of a frame
    goes with the frame's segment. A join that would put two segments of one video together, or a gap with
    another segment or gap, is left out (``_join``).

    Args:
        near: the near-duplicate group of each image.
        videos: the video group of each image taken from a video: ``video:<id>``, or a segment or a gap of it
            (``data/video_segments.segment_videos``).

    Returns:
        The group of each image of either mapping: a segment or a gap for a group that holds a frame of a cut
        video, else ``video:<id>`` (the smallest video id of the group) for a group that holds a frame of a
        whole video, else the near-duplicate group unchanged. A gap names the groups of the segments on its
        two sides (``gap_sides``).
    """
    if not videos:
        return dict(near)
    parent = {key: key for key in (*near.values(), *videos.values())}
    cuts = {group: {group} for group in videos.values() if is_cut(group)}
    for image_id, group in sorted(near.items()):
        if image_id in videos:
            _join(parent, cuts, group, videos[image_id])
    joined = {image_id: root_of(parent, group) for image_id, group in near.items()}
    joined.update({image_id: root_of(parent, video) for image_id, video in videos.items()})
    renamed = {
        group: GAP_MARK.join(root_of(parent, side) if side in parent else side for side in gap_sides(group))
        for group in set(joined.values())
        if is_gap_group(group)
    }
    return {image_id: renamed.get(group, group) for image_id, group in joined.items()}


def _join(parent: dict[str, str], cuts: dict[str, set[str]], first: str, second: str) -> None:
    """Join two groups, unless that would join what a cut video keeps apart.

    Args:
        parent: the parent of each group (union-find; changed in place).
        cuts: the segments and gaps each root holds (changed in place).
        first: a group.
        second: another group.
    """
    one, other = root_of(parent, first), root_of(parent, second)
    if one == other:
        return
    held = cuts.get(one, set()) | cuts.get(other, set())
    videos = [group.rpartition(SEGMENT_MARK)[0] for group in held]
    gap = any(is_gap_group(group) for group in held)
    if len(set(videos)) < len(videos) or (gap and len(held) > 1):
        return
    if held:
        root = min(held)
    else:
        root = min((one, other), key=lambda key: (not is_video_group(key), key))
    parent[one] = parent[other] = root
    parent[root] = root
    cuts[root] = held


def video_groups(project_dir: Path) -> dict[str, str]:
    """Read the video group of each image of a project taken from a video.

    Args:
        project_dir: the project folder.

    Returns:
        The group ``video:<id>`` of each frame; empty when the project has no image index or no video.

    Raises:
        DamagedFile: if the image index has not the expected shape.
        UnsupportedFormatVersion: if it is newer than this version understands.
    """
    return {image_id: place.group for image_id, place in video_frames(project_dir).items()}


def measure_groups(project_dir: Path, cut: bool = True) -> dict[str, str]:
    """Give the groups that keep the images that teach and the ones that measure apart.

    Args:
        project_dir: the project folder.
        cut: cut the videos into segments when they are too few (the app's own measure); False keeps every
            video whole (the export split: a dataset leaves the app, where a gap cannot be kept out).

    Returns:
        The near-duplicate groups joined with the videos (``with_videos``), the videos cut into segments
        when they are too few (``data/video_segments.segment_videos``); an image in neither is in no group
        (its own), as before.

    Raises:
        DamagedFile: if a file cannot be read or has not the expected shape.
        UnsupportedFormatVersion: if a file is newer than this version understands.
    """
    found = load_groups(project_dir)
    frames = video_frames(project_dir)
    videos = segment_videos(frames) if cut else {image_id: place.group for image_id, place in frames.items()}
    return with_videos({} if found is None else found.by_image, videos)
