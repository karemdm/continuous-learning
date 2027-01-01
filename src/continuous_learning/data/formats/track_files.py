"""What the track formats share: the boxes of each frame of a video, written and read (MOT, CVAT for video).

A track file describes one video: its frames in order (the frames the project holds of it, in the order of
``image_records.frames_of``), and on each frame boxes that may belong to a track (the identity of one object
across the frames). Both formats number the frames by their place in that order, not by the frame number in
the original video: MOT from 1 (``mot.py``), CVAT for video from 0 (``cvat_video.py``).

Writing takes a ``TrackVideo``: the name and size of the video and, for each frame, its boxes
(``FrameBox``: class, box relative to the image, track, held, flags). Reading gives a ``TrackScan``: the name
of the video and its frame count (what an import matches against the videos of the project), the size the
file gives, the class names and the boxes of each frame, in pixels, with the reasons of the boxes it could not
use. A held box is one a person has not confirmed (an interpolated box): MOT marks it with ``conf`` 0 and CVAT
with ``keyframe="0"``, so it comes back held.
"""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field

from continuous_learning.data.formats.box_scan import Size

MOT = "mot"
CVAT_VIDEO = "cvat_video"
TRACK_FORMATS: tuple[str, ...] = (MOT, CVAT_VIDEO)
FRAME_OUTSIDE = "box_frame_outside"  # the reason of a box on a frame the video does not have


@dataclass(frozen=True)
class FrameBox:
    """A box of a frame to write.

    Attributes:
        class_number: the position of its class among the classes of the type (from 0).
        bbox: ``x, y, width, height`` relative to the image.
        track: its track (from 1), or None for a box without one.
        held: True for a box no person confirmed (interpolated between keyframes).
        flags: the flags that are on (``occluded``, ``truncated``, ``difficult``).
    """

    class_number: int
    bbox: tuple[float, float, float, float]
    track: int | None = None
    held: bool = False
    flags: frozenset[str] = frozenset()


@dataclass(frozen=True)
class TrackVideo:
    """A video to write as a track file.

    Attributes:
        name: the file name the video was imported with.
        width: the width of its frames in pixels.
        height: the height of its frames in pixels.
        fps: its frame rate (MOT writes it in ``seqinfo.ini``).
        frames: the boxes of each frame, in the order of the frames (a frame with none has an empty list).
    """

    name: str
    width: int
    height: int
    fps: float
    frames: Sequence[Sequence[FrameBox]]

    def pixels(self, box: FrameBox) -> tuple[float, float, float, float]:
        """Give a box in pixels of the frame.

        Args:
            box: the box.

        Returns:
            ``left, top, width, height`` in pixels.
        """
        x, y, w, h = box.bbox
        return x * self.width, y * self.height, w * self.width, h * self.height


@dataclass(frozen=True)
class TrackBox:
    """A box a track file gives a frame.

    Attributes:
        name: the class name.
        box: ``left, top, width, height`` in pixels of the size the file gives (or of the frame).
        track: its track (from 1), or None.
        held: True when the file marks it as not confirmed.
        flags: the flags the file says are on.
    """

    name: str
    box: tuple[float, float, float, float]
    track: int | None = None
    held: bool = False
    flags: frozenset[str] = frozenset()


@dataclass(frozen=True)
class TrackScan:
    """A track file read.

    Attributes:
        format: ``mot`` or ``cvat_video``.
        video: the name of the video the file describes.
        frames: the number of frames the file says the video has.
        size: ``(width, height)`` of the frames the file gives, or None (the boxes are then in pixels of the
            frames of the project).
        names: the class names the file declares or uses, in order.
        boxes: the boxes of each frame, by its place in the video (from 0); frames without a box are left out.
        refused: the boxes the reader could not use, by reason.
    """

    format: str
    video: str
    frames: int
    size: Size | None
    names: list[str]
    boxes: dict[int, list[TrackBox]] = field(default_factory=dict)
    refused: dict[str, int] = field(default_factory=dict)

    @property
    def box_count(self) -> int:
        """Count the boxes read.

        Returns:
            The boxes on every frame.
        """
        return sum(len(found) for found in self.boxes.values())

    @property
    def tracks(self) -> list[int]:
        """List the tracks of the boxes read.

        Returns:
            The track numbers, sorted.
        """
        return sorted({box.track for found in self.boxes.values() for box in found if box.track is not None})

    @property
    def name_counts(self) -> dict[str, int]:
        """Count the boxes of each class name.

        Returns:
            The number of boxes by name, in the order of ``names``.
        """
        found = Counter(box.name for boxes in self.boxes.values() for box in boxes)
        return {name: found[name] for name in self.names if found[name]}


def used_names(declared: Sequence[str], boxes: dict[int, list[TrackBox]]) -> list[str]:
    """Give the declared names followed by the names the boxes use that were not declared.

    Args:
        declared: the names the file declares, in order.
        boxes: the boxes read, by frame.

    Returns:
        The names, in order, without repeats.
    """
    found = [box.name for position in sorted(boxes) for box in boxes[position]]
    return list(dict.fromkeys([*declared, *found]))
