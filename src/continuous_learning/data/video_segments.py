"""Cut the videos of a project into segments when they are too few to keep each one whole.

The frames of a video are one group, so they never teach and measure at once
(``data/groups.measure_groups``). With fewer than ``WHOLE_VIDEOS_MIN`` videos that rule leaves little or
nothing to measure: a single video holds every class, so keeping it whole to measure would take every example
away. Each video is then cut, in the order of its frames (the frame number, then the time, then the id), into
at most ``SEGMENTS`` contiguous segments of at least ``MIN_SEGMENT`` frames, with a gap of frames
(``GAP_SHARE`` of the video, at least one frame) between two segments:

- a **segment** (``video:<id>#<n>``) is a group drawn whole, like a whole video;
- a **gap** (``<segment>|<segment>``) is never drawn: the frames of a gap next to a segment kept to measure
  are kept aside with it (``labeling/classes/reserve.py``) or left out of the training of a fine-tuning whose
  validation holds it (``ml/core/split.py``), and the leakage rule leaves every gap out of the measures
  (``data/groups.near_examples``). So a frame that measures is never next to a frame that teaches.

The near-duplicate groups do not join two segments of one cut video (``data/groups.with_videos``): consecutive
frames are near-copies of each other, so they would make the video one group again. They still join a segment
with a near-copy outside its video (a still image, a frame of another video). A measure on segments of
the videos it learned from therefore stays optimistic (the frames show the same scene), so the screens say so
next to it (``same_video_count``).
"""

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from continuous_learning.core.errors_projects import DamagedFile
from continuous_learning.core.storage import read_json
from continuous_learning.projects.image_records import FORMAT_VERSION as IMAGES_VERSION
from continuous_learning.projects.image_records import (
    GAP_MARK,
    IMAGES_FILE,
    SEGMENT_MARK,
    frame_order,
    is_video_group,
)

WHOLE_VIDEOS_MIN = 5  # from this many videos on, each video stays whole (one is at most a fifth of them)
SEGMENTS = 10  # the most segments of a video: a share of each class is drawn by tenths of the video
MIN_SEGMENT = 2  # the fewest frames of a segment
GAP_SHARE = 0.02  # the frames of a gap, as a share of the frames of the video


@dataclass(frozen=True)
class FramePlace:
    """Where a frame of a project sits in its video.

    Attributes:
        group: the group of the video, ``video:<id>``.
        frame: the number of the frame in the video (0 when the entry has none).
        time: the time of the frame in the video, in seconds (0 when the entry has none).
    """

    group: str
    frame: int
    time: float


def frame_places(project_dir: Path) -> dict[str, FramePlace]:
    """Read the video and the place in it of each image of a project taken from a video.

    Args:
        project_dir: the project folder.

    Returns:
        The place of each frame; empty when the project has no image index or no video.

    Raises:
        DamagedFile: if the image index has not the expected shape.
        UnsupportedFormatVersion: if it is newer than this version understands.
    """
    path = project_dir / IMAGES_FILE
    if not path.exists():
        return {}
    data = read_json(path, IMAGES_VERSION, backup=True)
    try:
        return {
            str(key): FramePlace(str(entry["group"]), int(entry.get("frame", 0)), float(entry.get("time", 0)))
            for key, entry in data["images"].items()
            if is_video_group(str(entry.get("group", "")))
        }
    except (KeyError, TypeError, ValueError, AttributeError) as error:
        raise DamagedFile(path) from error


def segment_videos(frames: Mapping[str, FramePlace]) -> dict[str, str]:
    """Give the group of each frame: its video, or with too few videos, a segment or a gap of it.

    Args:
        frames: the place of each frame (``frame_places``).

    Returns:
        The group of each frame: ``video:<id>`` with ``WHOLE_VIDEOS_MIN`` videos or more, or for a video too
        short to cut; else its segment ``video:<id>#<n>`` or its gap ``video:<id>#<n>|video:<id>#<n+1>``.
    """
    by_video: dict[str, list[str]] = defaultdict(list)
    for image_id, place in frames.items():
        by_video[place.group].append(image_id)
    if len(by_video) >= WHOLE_VIDEOS_MIN:
        return {image_id: place.group for image_id, place in frames.items()}
    groups: dict[str, str] = {}
    for video, ids in by_video.items():
        ordered = sorted(
            ids, key=lambda image_id: frame_order(frames[image_id].frame, frames[image_id].time, image_id)
        )
        groups.update(cut_video(video, ordered))
    return groups


def cut_video(video: str, ordered: Sequence[str]) -> dict[str, str]:
    """Cut the frames of a video into contiguous segments with a gap between two of them.

    Args:
        video: the group of the video, ``video:<id>``.
        ordered: its frames, in the order of the video.

    Returns:
        The group of each frame: at most ``SEGMENTS`` segments of about the same size, at least
        ``MIN_SEGMENT`` frames each, a gap of ``GAP_SHARE`` of the frames (at least one) between two; the
        video whole when it is too short for two segments.
    """
    count = len(ordered)
    gap = max(1, round(count * GAP_SHARE))
    pieces = min(SEGMENTS, (count + gap) // (MIN_SEGMENT + gap))
    if pieces < 2:
        return dict.fromkeys(ordered, video)
    size, extra = divmod(count - (pieces - 1) * gap, pieces)
    groups: dict[str, str] = {}
    start = 0
    for number in range(pieces):
        segment = f"{video}{SEGMENT_MARK}{number}"
        if number:
            between = f"{video}{SEGMENT_MARK}{number - 1}{GAP_MARK}{segment}"
            groups.update(dict.fromkeys(ordered[start : start + gap], between))
            start += gap
        length = size + (1 if number < extra else 0)
        groups.update(dict.fromkeys(ordered[start : start + length], segment))
        start += length
    return groups


def is_cut(group: str) -> bool:
    """Tell whether a group is a segment or a gap of a video cut into segments.

    Args:
        group: a group id of ``data/groups.measure_groups``.

    Returns:
        True for ``video:<id>#<n>`` and its gaps.
    """
    return is_video_group(group) and SEGMENT_MARK in group


def same_video_count(ids: Iterable[str], groups: Mapping[str, str]) -> int:
    """Count the images that measure on a segment of a video cut into segments.

    Args:
        ids: the images kept to measure.
        groups: the group of each image (``data/groups.measure_groups``).

    Returns:
        How many of them are in a segment (not a gap) of a video cut into segments: a measure on them can be
        optimistic, since the examples may come from the same video.
    """
    return sum(
        1 for image_id in ids if is_cut(groups.get(image_id, "")) and GAP_MARK not in groups.get(image_id, "")
    )
