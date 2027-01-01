"""Frames of a video as images of a task: which frames to take, how they are named and where the video stays.

A video is read in the ML Python (``ml/workers/video_frames.py``, OpenCV of the ``video`` extra); this module
holds what does not decode anything, so the core stays without OpenCV:

- the **plan**: the frames to take, one every N frames or every X seconds between a start and an end (one per
  second by default), at most ``max_frames`` spread evenly over the range; a frame nearly equal to the
  last frame taken is skipped unless asked otherwise (the worker compares them; the skipped are counted);
- the **candidates**: the JPEG files the worker wrote, as ordinary files of an image import, each with the
  ``video``, ``frame`` and ``time`` it comes from and the group ``video:<id>``;
- the **original**: the video is copied once to ``<project>/videos/<id><ext>`` with what was read of it
  (``<id>.json``: name, frame rate, frames, size, frames taken, frames skipped as nearly equal), read back by
  ``read_video`` and ``project_videos``.
"""

import functools
import math
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from continuous_learning.core.errors import AppError
from continuous_learning.core.errors_data import (
    FileNotFound,
    VideoNotReadable,
    VideoRangeEmpty,
    VideoRangeReversed,
    VideoTypeUnsupported,
)
from continuous_learning.core.storage import JsonObject, read_json, write_bytes, write_json
from continuous_learning.core.system_folders import absolute_path
from continuous_learning.projects.image_records import VIDEO_GROUP_PREFIX, Candidate, VideoFrame

VIDEO_EXTENSIONS: tuple[str, ...] = (
    ".mp4",
    ".avi",
    ".mov",
    ".mkv",
    ".webm",
    ".m4v",
    ".mpg",
    ".mpeg",
    ".wmv",
)
VIDEOS_FOLDER = "videos"  # in the project folder: the originals and what was read of them
GROUP_PREFIX = VIDEO_GROUP_PREFIX  # the group of the frames of a video: this and the id of the video
DEFAULT_EVERY_SECONDS = 1.0
MIN_EVERY_SECONDS = 0.001  # the shortest step in seconds a plan accepts (under a frame takes every frame)
DEFAULT_MAX_FRAMES = 1000  # frames one import takes at most unless asked otherwise
MAX_FRAMES_LIMIT = 100_000
FRAME_NAME = "f{frame:07d}.jpg"  # the file of a frame (f0000042.jpg); the video worker gets it in its spec
TIME_DIGITS = 3  # the time of a frame is kept to the millisecond
VIDEO_FORMAT = 1


@dataclass(frozen=True)
class VideoInfo:
    """What the probe of a video read.

    Attributes:
        fps: frames per second.
        frames: the number of frames.
        width: width of a frame in pixels.
        height: height of a frame in pixels.
    """

    fps: float
    frames: int
    width: int
    height: int

    @property
    def duration(self) -> float:
        """Give the length of the video.

        Returns:
            Seconds.
        """
        return self.frames / self.fps

    def to_json(self) -> JsonObject:
        """Turn the information into JSON.

        Returns:
            ``fps``, ``frames``, ``duration`` (seconds), ``width`` and ``height``.
        """
        return {
            "fps": self.fps,
            "frames": self.frames,
            "duration": round(self.duration, TIME_DIGITS),
            "width": self.width,
            "height": self.height,
        }


@dataclass(frozen=True)
class FramePlan:
    """How to take frames from a video.

    Attributes:
        every_frames: take one frame every this many frames; None to go by ``every_seconds``.
        every_seconds: take one frame every this many seconds (used when ``every_frames`` is None).
        start: the time of the first frame that may be taken, in seconds.
        end: the time after which no frame is taken, in seconds; None for the end of the video.
        max_frames: the most frames to take; more are spread evenly over the range.
        skip_similar: leave out a frame nearly equal to the last frame taken (the worker compares them).
    """

    every_frames: int | None = None
    every_seconds: float = DEFAULT_EVERY_SECONDS
    start: float = 0.0
    end: float | None = None
    max_frames: int = DEFAULT_MAX_FRAMES
    skip_similar: bool = True

    def to_json(self) -> JsonObject:
        """Turn the plan into JSON (the arguments of a job that is queued again).

        Returns:
            The fields of the plan.
        """
        return {
            "every_frames": self.every_frames,
            "every_seconds": self.every_seconds,
            "start": self.start,
            "end": self.end,
            "max_frames": self.max_frames,
            "skip_similar": self.skip_similar,
        }

    @classmethod
    def from_json(cls, data: JsonObject) -> "FramePlan":
        """Read a plan written by ``to_json``.

        Args:
            data: the fields.

        Returns:
            The plan; one written before frames could be skipped skips none.
        """
        every_frames = data.get("every_frames")
        end = data.get("end")
        return cls(
            every_frames=None if every_frames is None else int(every_frames),
            every_seconds=float(data.get("every_seconds", DEFAULT_EVERY_SECONDS)),
            start=float(data.get("start", 0.0)),
            end=None if end is None else float(end),
            max_frames=int(data.get("max_frames", DEFAULT_MAX_FRAMES)),
            skip_similar=bool(data.get("skip_similar", False)),
        )


def check_video(path: str) -> Path:
    """Validate the video given for an import.

    Args:
        path: the file as typed (``~`` is expanded), a full path.

    Returns:
        The absolute file.

    Raises:
        FolderNotAbsolute: if it is not a full path.
        FileNotFound: if it does not exist or is not a file.
        VideoTypeUnsupported: if its extension is not one of ``VIDEO_EXTENSIONS``.
    """
    video = absolute_path(path)
    if not video.is_file():
        raise FileNotFound(path)
    if video.suffix.lower() not in VIDEO_EXTENSIONS:
        raise VideoTypeUnsupported(path)
    return video.resolve()


def check_info(info: VideoInfo, path: str) -> None:
    """Refuse a video whose probe found no frame rate, no frame or no size.

    Args:
        info: what the probe read.
        path: the video, for the error.

    Raises:
        VideoNotReadable: if a value is missing.
    """
    if not (info.fps > 0 and info.frames > 0 and info.width > 0 and info.height > 0):
        raise VideoNotReadable(path)


def frame_range(info: VideoInfo, plan: FramePlan) -> tuple[int, int]:
    """Give the first and the last frame the plan may take.

    Args:
        info: the video.
        plan: the plan.

    Returns:
        The two frame numbers, both included.

    Raises:
        VideoRangeReversed: if the end is not after the start.
        VideoRangeEmpty: if no frame lies between the start and the end (a start at or after the end of the
            video included).
    """
    if plan.end is not None and plan.end <= plan.start:
        raise VideoRangeReversed()
    if not plan.start < info.duration:  # also keeps a huge start from overflowing below
        raise VideoRangeEmpty()
    first = math.ceil(plan.start * info.fps - 1e-9)
    last = info.frames - 1
    if plan.end is not None:  # an end past the video is its end
        last = min(last, math.floor(min(plan.end, info.duration) * info.fps + 1e-9))
    if first > last:
        raise VideoRangeEmpty()
    return first, last


def spread(frames: Sequence[int], most: int) -> list[int]:
    """Keep at most ``most`` frames, evenly spread from the first to the last.

    Args:
        frames: the frames, in order (a ``range`` is not listed: only the frames kept are read).
        most: the most to keep (at least 1).

    Returns:
        The frames kept, in order.
    """
    if len(frames) <= most:
        return list(frames)
    if most == 1:
        return [frames[0]]
    step = (len(frames) - 1) / (most - 1)
    return [frames[round(index * step)] for index in range(most)]


def frame_step(info: VideoInfo, plan: FramePlan) -> float:
    """Give the frames between two frames the plan takes.

    Args:
        info: the video.
        plan: the plan.

    Returns:
        ``every_frames``, or ``every_seconds`` in frames; at least 1 (a shorter step takes every frame).
    """
    if plan.every_frames is not None:
        return float(plan.every_frames)
    return max(plan.every_seconds * info.fps, 1.0)


def planned_count(info: VideoInfo, plan: FramePlan) -> int:
    """Count the frames the steps of the plan reach, before ``max_frames`` is applied.

    Args:
        info: the video.
        plan: the plan.

    Returns:
        The number of steps from the first frame of the range to its last.

    Raises:
        VideoRangeEmpty: if no frame lies between the start and the end.
    """
    first, last = frame_range(info, plan)
    return math.floor((last - first) / frame_step(info, plan) + 1e-9) + 1


def frame_numbers(info: VideoInfo, plan: FramePlan) -> list[int]:
    """Give the frames the plan takes.

    Only the steps kept are computed, so the work grows with ``max_frames``, not with the length of the video
    or the smallness of the step.

    Args:
        info: the video.
        plan: the plan.

    Returns:
        The frame numbers, in order, without repeats; at most ``plan.max_frames``, spread over the range.

    Raises:
        VideoRangeEmpty: if no frame lies between the start and the end.
    """
    first, last = frame_range(info, plan)
    step = frame_step(info, plan)
    steps = spread(range(planned_count(info, plan)), plan.max_frames)
    return sorted({min(last, first + round(index * step)) for index in steps})


def plan_summary(info: VideoInfo, plan: FramePlan, name: str) -> JsonObject:
    """Describe what an import of the video with the plan takes, for the plan the interface shows.

    Args:
        info: the video.
        plan: the plan.
        name: the file name of the video.

    Returns:
        ``video`` (``name`` and ``VideoInfo.to_json``) and ``plan`` (the plan, ``count`` of frames taken,
        ``first`` and ``last`` frame numbers and ``capped``: true when ``max_frames`` left frames out).

    Raises:
        VideoRangeEmpty: if no frame lies between the start and the end.
    """
    planned = planned_count(info, plan)
    frames = frame_numbers(info, plan)
    return {
        "video": {"name": name, **info.to_json()},
        "plan": {
            **plan.to_json(),
            **({"every_seconds": None} if plan.every_frames is not None else {}),
            "count": len(frames),
            "first": frames[0],
            "last": frames[-1],
            "capped": planned > len(frames),
        },
    }


def frame_file(frame: int) -> str:
    """Name the file the worker writes for a frame.

    Args:
        frame: the frame number.

    Returns:
        ``FRAME_NAME`` filled with the frame number: ``f<number>.jpg`` with seven digits.
    """
    return FRAME_NAME.format(frame=frame)


def frame_candidates(
    folder: Path, video: Path, video_id: str, fps: float, frames: list[int]
) -> list[Candidate]:
    """Give the frames the worker wrote as files of an image import.

    Args:
        folder: the folder the worker wrote the frames to.
        video: the video they come from.
        video_id: the id of the video.
        fps: the frame rate of the video, for the time of each frame.
        frames: the frames written, in order.

    Returns:
        One candidate per frame, named ``<video name>_f<number>.jpg``, in the group ``video:<id>``; its
        source is the video followed by its name, so the frames of one video share a folder.
    """
    group = f"{GROUP_PREFIX}{video_id}"
    candidates: list[Candidate] = []
    for frame in frames:
        name = f"{video.stem}_{frame_file(frame)}"
        origin = VideoFrame(video_id, frame, round(frame / fps, TIME_DIGITS))
        candidates.append(Candidate(folder / frame_file(frame), name, group, str(video / name), video=origin))
    return candidates


def keep_original(
    project_dir: Path, video: Path, video_id: str, info: VideoInfo, taken: int, skipped: int = 0
) -> Path:
    """Copy the video into the project (once) and write what was read of it beside it.

    Args:
        project_dir: the folder of the project.
        video: the video.
        video_id: its id.
        info: what the probe read.
        taken: the frames this import took.
        skipped: the frames of the plan this import left out as nearly equal to the frame before them.

    Returns:
        The copy, ``videos/<id><ext>``.

    Raises:
        DiskFull: if the disk has no space left (no partial copy is left behind).
        OSError: if the copy failed (no partial copy is left behind).
    """
    folder = project_dir / VIDEOS_FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    kept = folder / f"{video_id}{video.suffix.lower()}"
    if not kept.is_file():
        write_bytes(kept, functools.partial(copy_into, video))
    data: JsonObject = {
        "format_version": VIDEO_FORMAT,
        "id": video_id,
        "name": video.name,
        "source": str(video),
        "file": kept.name,
        **info.to_json(),
        "taken": taken,
        "skipped": skipped,
    }
    write_json(folder / f"{video_id}.json", data)
    return kept


def copy_into(source: Path, handle: BinaryIO) -> None:
    """Copy a file into an open file (the temporary file of an atomic write).

    Args:
        source: the file to copy.
        handle: the open file the bytes go to.
    """
    with source.open("rb") as stream:
        shutil.copyfileobj(stream, handle)


def read_video(project_dir: Path, video_id: str) -> JsonObject | None:
    """Read what was kept of a video of the project (``keep_original``).

    Args:
        project_dir: the folder of the project.
        video_id: the id of the video.

    Returns:
        The content of ``videos/<id>.json`` (``name``, ``fps``, ``frames``, ``width``, ``height``...), or None
        when it is missing or cannot be read (a video id is hex, so a path is never built from another value).
    """
    if not video_id.isalnum():
        return None
    try:
        return read_json(project_dir / VIDEOS_FOLDER / f"{video_id}.json", VIDEO_FORMAT)
    except (AppError, OSError):
        return None


def project_videos(project_dir: Path) -> dict[str, JsonObject]:
    """Read what was kept of every video of the project.

    Args:
        project_dir: the folder of the project.

    Returns:
        The content of each ``videos/<id>.json`` that can be read, by video id, sorted by id.
    """
    folder = project_dir / VIDEOS_FOLDER
    found: dict[str, JsonObject] = {}
    for path in sorted(folder.glob("*.json")) if folder.is_dir() else ():
        data = read_video(project_dir, path.stem)
        if data is not None:
            found[path.stem] = data
    return found
