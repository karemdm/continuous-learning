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
  also across classes. A video is drawn whole (every class of its frames with it) only when no class goes
  above its share; when none fits, the next one of the draw is drawn if that brings the class nearer its
  share.
- **Segments of a video**: with too few videos to keep each one whole, a video is cut into segments with a gap
  of frames between two of them (``data/video_segments.py``). A segment is drawn like a whole video, with the
  gaps next to it (``kept_with``): a gap between two segments drawn measures, a gap next to a frame that
  teaches neither teaches nor measures (the leakage rule leaves it out). The gaps count in the share, so the
  frames kept aside stay near the share asked. The segments of a video are drawn side by side
  (``draw_order``) and a class stops at the first segment that does not fit, so it keeps one stretch of the
  video and few gaps are needed.
- **Class by class**: the classes draw from the rarest to the most common, and the frames of a class another
  class already kept aside (a segment holds every class of its frames) count in its share.
- **Reproducible and independent of the order**: an image is ranked by a hash of the seed and its id, so the
  same labelled images give the same choice whatever the order they are listed in.
"""

import hashlib
from collections import Counter, defaultdict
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
        The ids reserved, sorted: about ``share_count`` of each class, the gaps of a cut video included, drawn
        at random by whole groups, each video (or segment of a video, with its gaps) whole.
    """
    classes = dict(items)
    by_image = groups or {}
    members = _members(classes)
    frames, beside = _video_frames(classes, by_image)
    wanted = {name: share_count(len(ids), percent) for name, ids in members.items()}
    chosen: set[str] = set()
    for name in sorted(members, key=lambda key: (len(members[key]), key)):
        drawable = [
            key for key in members[name] if key not in chosen and not is_gap_group(by_image.get(key, ""))
        ]
        skipped: list[tuple[list[str], set[str], bool]] = []
        stopped: set[str] = set()  # the cut videos whose stretch ended for this class
        for chunk in _group_chunks(drawable, by_image, seed):
            group = by_image.get(chunk[0], chunk[0])
            video = group.rpartition(SEGMENT_MARK)[0] if is_video_group(group) else ""
            if video in stopped:
                continue
            taken = kept_with(chunk, group, frames, beside) - chosen
            if _fits(taken, chosen, classes, (members, wanted)):
                chosen |= taken
                continue
            skipped.append((chunk, taken, is_video_group(group)))
            if video:
                stopped.add(video)
        chosen |= _nearest(skipped, name, chosen, classes, (members, wanted))
    return sorted(chosen)


def kept_with(
    chunk: Sequence[str], group: str, frames: Mapping[str, list[str]], beside: Mapping[str, list[str]]
) -> set[str]:
    """Give the images kept aside when a chunk of a class is drawn.

    Args:
        chunk: the images of the class in one group.
        group: their group.
        frames: the labelled frames of each video, segment and gap.
        beside: the gaps next to each segment.

    Returns:
        The chunk for a near-duplicate group (the other classes of the group are not drawn with it); every
        labelled frame of a video, or of a segment and the gaps next to it.
    """
    if not is_video_group(group):
        return set(chunk)
    return set(frames[group]).union(*(frames[gap] for gap in beside.get(group, ())))


def _fits(
    taken: set[str],
    chosen: set[str],
    classes: Mapping[str, str],
    shares: tuple[Mapping[str, list[str]], Mapping[str, int]],
) -> bool:
    """Tell whether images can be kept aside: no class above its share, and every class keeps an example.

    Args:
        taken: the images to add.
        chosen: the images kept aside so far.
        classes: the class of each labelled image.
        shares: the images of each class, and how many of them are to be kept aside.

    Returns:
        True when ``taken`` is not empty, each of its classes stays within its share, and every class keeps an
        image to teach.
    """
    members, wanted = shares
    added = Counter(classes[key] for key in taken)
    within = all(
        len(chosen.intersection(members[name])) + count <= wanted[name] for name, count in added.items()
    )
    return bool(taken) and within and _keeps_examples(chosen | taken, members)


def _nearest(
    skipped: Sequence[tuple[list[str], set[str], bool]],
    name: str,
    chosen: set[str],
    classes: Mapping[str, str],
    shares: tuple[Mapping[str, list[str]], Mapping[str, int]],
) -> set[str]:
    """Complete the share of a class with the first group of the draw that did not fit.

    Args:
        skipped: the groups of the class that did not fit, in the order of the draw: its images of the class,
            what drawing it keeps aside, and whether it is a video or a segment.
        name: the class.
        chosen: the images kept aside so far.
        classes: the class of each labelled image.
        shares: the images of each class, and how many of them are to be kept aside.

    Returns:
        Nothing when the class has its share or no group is left. Else, for that group: the first images the
        class is short of for a near-duplicate group; a video or a segment whole (with its gaps) when that
        brings the class nearer its share and every class keeps an example.
    """
    members, wanted = shares
    short = wanted[name] - len(chosen.intersection(members[name]))
    if short <= 0 or not skipped:
        return set()
    chunk, taken, video = skipped[0]
    if not video:
        part = set(chunk[:short]) - chosen
        return part if _keeps_examples(chosen | part, members) else set()
    taken = taken - chosen
    count = sum(classes[key] == name for key in taken)
    return taken if count <= 2 * short and _keeps_examples(chosen | taken, members) else set()


def _video_frames(
    classes: Mapping[str, str], groups: Mapping[str, str]
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Gather the labelled frames of each video, segment and gap, and the gaps next to each segment.

    Args:
        classes: the class of each labelled image.
        groups: the group of each image.

    Returns:
        The frames of each video group (``video:<id>``, a segment or a gap), and the gaps beside each segment.
    """
    frames: dict[str, list[str]] = defaultdict(list)
    for image_id in sorted(classes):
        group = groups.get(image_id, "")
        if is_video_group(group):
            frames[group].append(image_id)
    beside: dict[str, list[str]] = defaultdict(list)
    for group in sorted(frames):
        if is_gap_group(group):
            for side in gap_sides(group):
                beside[side].append(group)
    return frames, beside


def _keeps_examples(chosen: set[str], members: Mapping[str, list[str]]) -> bool:
    """Tell whether every class keeps an image to teach.

    Args:
        chosen: the images kept aside.
        members: the images of each class.

    Returns:
        True when each class has an image not in ``chosen``.
    """
    return all(any(key not in chosen for key in ids) for ids in members.values())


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
