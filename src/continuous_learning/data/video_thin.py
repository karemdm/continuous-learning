"""Keep one frame in N of each video: the frames of a choice that thinning would leave out.

A video imported at a high rate gives many frames that show nearly the same scene. Thinning keeps, for each
video, the first frame of the choice and then one in every ``every`` frames of it, in the order of the frames
(the frame number, then the time, then the id); the others are the ones to leave out. Images that are not
frames of a video are never left out. The caller excludes the frames left out (``data/media/exclusions.py``),
so they stay in the project and can be restored.

``frames_of`` gives the frames of one video in the same order, for a list limited to that video.
"""

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from continuous_learning.projects.image_records import ImageRecord

EVERY_MIN = 2  # keeping one in one would leave nothing out
EVERY_MAX = 100


@dataclass(frozen=True)
class Thinning:
    """What keeping one frame in N of a choice does.

    Attributes:
        videos: the videos the chosen frames come from.
        frames: the chosen images that are frames of a video.
        kept: the ids of the frames kept, in the order of their video and frame.
        left_out: the ids of the frames left out, in the same order.
    """

    videos: int
    frames: int
    kept: list[str]
    left_out: list[str]


def thin_frames(records: Mapping[str, ImageRecord], ids: Iterable[str], every: int) -> Thinning:
    """Keep one frame in ``every`` of each video among the chosen images.

    Args:
        records: the images the choice may hold (the active images of the project), by id.
        ids: the chosen ids; ids not in ``records`` and images that are not frames of a video are ignored.
        every: keep one frame in this many (``EVERY_MIN`` or more).

    Returns:
        The videos, the frames and which of them are kept and left out.
    """
    by_video: dict[str, list[tuple[int, float, str]]] = defaultdict(list)
    for key in dict.fromkeys(ids):
        record = records.get(key)
        if record is not None and record.video is not None:
            by_video[record.video.video].append((record.video.frame, record.video.time, key))
    kept: list[str] = []
    left_out: list[str] = []
    for video in sorted(by_video):
        for index, (_frame, _time, key) in enumerate(sorted(by_video[video])):
            (kept if index % every == 0 else left_out).append(key)
    return Thinning(len(by_video), len(kept) + len(left_out), kept, left_out)


def frames_of(records: Mapping[str, ImageRecord], video: str) -> list[str]:
    """Give the frames of one video in the order of the frames (the frame number, then the time, then the id).

    Args:
        records: the images of the project, by id.
        video: the id of the video.

    Returns:
        The ids of its frames; empty for a video the project does not have.
    """
    found = [
        (record.video.frame, record.video.time, key)
        for key, record in records.items()
        if record.video is not None and record.video.video == video
    ]
    return [key for _frame, _time, key in sorted(found)]
