"""Choose which labelled images to keep aside to measure the models (the quick "reserve a share" action).

A person who labels by hand has no dataset to import, so the images kept to measure come from the images
already labelled. The draw is:

- **Random, stratified by class**: each class gives the same share of its images, so every class has
  something to be measured on. A class with one image keeps it to teach.
- **Always leaves examples**: at least one image of each class stays as an example.
- **Whole near-duplicate groups**: when the project knows the near-duplicate groups of its images, the draw
  keeps whole groups (``fill_whole``), so an image kept to measure seldom shares its group with an example
  (the measure leaves such an image out). Only the last group taken may be split, when no whole group fits
  in what is left of the share.
- **Whole videos**: the frames of a video are one group (``data/groups.measure_groups``) that is never split,
  also across classes: a video partly drawn is completed when every class still keeps an example, else left
  out of the draw (``whole_videos``), so the share may end a little above or below the one asked.
- **Segments of a video**: with too few videos to keep each one whole, a video is cut into segments with a gap
  of frames between two of them (``data/video_segments.py``). A segment is drawn like a whole video; a gap is
  never drawn, but the gaps next to a segment drawn are kept aside with it (``with_gaps``): the leakage rule
  leaves them out of the measures, so they neither teach nor measure. The segments of a video are drawn side
  by side (``draw_order``), so few gaps are needed; a segment partly drawn is completed only when at least
  half of it was drawn, else left out.
- **Reproducible and independent of the order**: an image is ranked by a hash of the seed and its id, so the
  same labelled images give the same choice whatever the order they are listed in.
"""

import hashlib
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence

from continuous_learning.projects.image_records import (
    SEGMENT_MARK,
    gap_sides,
    is_gap_group,
    is_video_group,
)

SHARE_MIN = 5  # the same bounds as the share typed in the dialog
SHARE_MAX = 90
DEFAULT_SHARE = 20
# The stratum of an image that has no class (a box type image with no box, only marked complete)
NO_CLASS = ""


def default_seed(project_id: str) -> int:
    """Give the seed of a project: the same for every draw, so drawing again gives the same images.

    Args:
        project_id: the project id.

    Returns:
        A 32-bit number derived from the id.
    """
    return int.from_bytes(hashlib.sha256(project_id.encode("utf-8")).digest()[:4], "big")


def rank(seed: int, text: str) -> str:
    """Rank a text for a draw or a split (a hash, so the order does not depend on the order of the files).

    Args:
        seed: the seed.
        text: an image id or a group name.

    Returns:
        A hex digest to sort by.
    """
    return hashlib.sha256(f"{seed}:{text}".encode()).hexdigest()


def share_count(size: int, percent: int) -> int:
    """Give how many images of a class of ``size`` images are reserved.

    Args:
        size: the images of the class.
        percent: the share, from ``SHARE_MIN`` to ``SHARE_MAX``.

    Returns:
        The share rounded to the nearest image, at least one when the class has two or more images, and never
        all of them.
    """
    if size < 2:
        return 0
    return min(size - 1, max(1, round(size * percent / 100)))


def fill_whole(chunks: Iterable[Sequence[str]], count: int) -> list[str]:
    """Take ``count`` ids from chunks (near-duplicate groups) in their order, keeping each chunk whole.

    Args:
        chunks: the chunks, in the order of the draw.
        count: how many ids to take.

    Returns:
        The ids taken: every chunk that still fits whole, in order; when that falls short, the first ids of
        the smallest chunk that did not fit (the one that leaves the fewest of its images on the other side).
    """
    chosen: list[str] = []
    split: list[Sequence[str]] = []
    for chunk in chunks:
        if len(chosen) >= count:
            break
        if len(chosen) + len(chunk) <= count:
            chosen.extend(chunk)
        else:
            split.append(chunk)
    if split and len(chosen) < count:
        chosen.extend(min(split, key=len)[: count - len(chosen)])
    return chosen


def _group_chunks(members: Iterable[str], groups: Mapping[str, str], seed: int) -> list[list[str]]:
    """Gather the images of a class by near-duplicate group, in the order of the draw.

    Args:
        members: the image ids of the class.
        groups: the near-duplicate group of each image (an image without one is its own group).
        seed: the seed.

    Returns:
        The groups, each one's images ranked, ranked by their best image (so with no groups the order is
        the rank of the images); the segments of a cut video follow each other (``draw_order``).
    """
    together: dict[str, list[str]] = defaultdict(list)
    for image_id in members:
        together[groups.get(image_id, image_id)].append(image_id)
    chunks = {group: sorted(ids, key=lambda key: rank(seed, key)) for group, ids in together.items()}
    order = draw_order({group: ids[0] for group, ids in chunks.items()}, seed)
    return [chunks[group] for group in sorted(chunks, key=lambda group: order[group])]


def draw_order(firsts: Mapping[str, str], seed: int) -> dict[str, tuple[str, int]]:
    """Give the place of each group in a draw: at random, the segments of a cut video side by side.

    The segments of a video are taken from one drawn at random, forward to the last, then backward from the
    one before it, so the ones drawn form one stretch of the video with a gap only at its two ends.

    Args:
        firsts: each group and its best ranked image.
        seed: the seed.

    Returns:
        The key to sort each group by.
    """
    keys: dict[str, tuple[str, int]] = {}
    runs: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for group, first in firsts.items():
        video, mark, number = group.rpartition(SEGMENT_MARK)
        if mark and number.isdigit() and is_video_group(group) and not is_gap_group(group):
            runs[video].append((int(number), group))
        else:
            keys[group] = (rank(seed, first), 0)
    for video, segments in runs.items():
        segments.sort()
        start = int(rank(seed, video), 16) % len(segments)
        walk = segments[start:] + segments[:start][::-1]
        keys.update({group: (rank(seed, video), place) for place, (_, group) in enumerate(walk)})
    return keys


def choose_reserved(
    items: Iterable[tuple[str, str]], percent: int, seed: int, groups: Mapping[str, str] | None = None
) -> list[str]:
    """Decide which labelled images are reserved to measure.

    Args:
        items: ``(image_id, class_id)`` of each labelled image (each image once).
        percent: the share of each class to reserve.
        seed: the seed of the draw.
        groups: the group of each image (near-duplicates and videos), or None when the project has none.

    Returns:
        The ids reserved, sorted: ``share_count`` of each class, drawn at random by whole groups, each
        video (or segment of a video) whole (``whole_videos``), with the gaps next to a segment drawn
        (``with_gaps``).
    """
    classes = dict(items)
    by_image = groups or {}
    chosen: list[str] = []
    for members in _members(classes).values():
        drawable = [image_id for image_id in members if not is_gap_group(by_image.get(image_id, ""))]
        chunks = _group_chunks(drawable, by_image, seed)
        chosen.extend(fill_whole(chunks, share_count(len(members), percent)))
    return sorted(with_gaps(whole_videos(chosen, classes, by_image), classes, by_image))


def whole_videos(chosen: Iterable[str], classes: Mapping[str, str], groups: Mapping[str, str]) -> set[str]:
    """Keep every video on one side of a draw: complete a video partly drawn, or leave it out.

    Args:
        chosen: the ids drawn.
        classes: the class of each labelled image.
        groups: the group of each image (a video is ``video:<id>``).

    Returns:
        The ids drawn, where each video is drawn whole or not at all: whole when every class still keeps an
        image to teach, else not at all; a segment of a cut video is completed only when at least half of it
        was drawn, so the share stays near the one asked. Videos are settled in the order of their group id.
    """
    taken = set(chosen)
    by_class = _members(classes).values()
    videos: dict[str, list[str]] = defaultdict(list)
    for image_id in classes:
        group = groups.get(image_id, "")
        if is_video_group(group):
            videos[group].append(image_id)
    for group in sorted(videos):
        inside = [image_id for image_id in videos[group] if image_id in taken]
        if not inside or len(inside) == len(videos[group]):
            continue
        whole = taken.union(videos[group])
        most = SEGMENT_MARK not in group or 2 * len(inside) >= len(videos[group])
        if most and all(any(image_id not in whole for image_id in members) for members in by_class):
            taken = whole
        else:
            taken.difference_update(inside)
    return taken


def with_gaps(chosen: Iterable[str], classes: Mapping[str, str], groups: Mapping[str, str]) -> set[str]:
    """Keep aside the frames of the gaps next to a segment drawn, so that none of them teaches.

    Args:
        chosen: the ids drawn, each segment whole.
        classes: the class of each labelled image.
        groups: the group of each image (a gap is ``<segment>|<segment>``).

    Returns:
        The ids drawn with the labelled frames of each gap next to a segment drawn; when keeping a gap aside
        would leave a class with no image to teach, the segments drawn next to it are left out of the draw
        instead. Gaps are settled in the order of their group id.
    """
    taken = set(chosen)
    by_class = _members(classes).values()
    gaps: dict[str, list[str]] = defaultdict(list)
    for image_id in classes:
        group = groups.get(image_id, "")
        if is_gap_group(group):
            gaps[group].append(image_id)
    for gap in sorted(gaps):
        sides = set(gap_sides(gap))
        drawn = [image_id for image_id in taken if groups.get(image_id, "") in sides]
        if not drawn:
            continue
        whole = taken.union(gaps[gap])
        if all(any(image_id not in whole for image_id in members) for members in by_class):
            taken = whole
        else:
            taken.difference_update(drawn)
    return taken


def _members(classes: Mapping[str, str]) -> dict[str, list[str]]:
    """Gather the images of each class.

    Args:
        classes: the class of each image.

    Returns:
        The image ids of each class.
    """
    members: dict[str, list[str]] = defaultdict(list)
    for image_id, class_id in classes.items():
        members[class_id].append(image_id)
    return members
