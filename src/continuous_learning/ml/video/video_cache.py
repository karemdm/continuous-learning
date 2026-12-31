"""What was read of a video, kept in memory so that it is read once.

The plan of an import shows the facts of a video (frame rate, frames, size) and a few thumbnails, and it is
read again on each change of a choice; the import job then needs the same facts. A video is known by its
path, its size and the time it was last changed, so a video replaced at the same path is read again. Both the
probe and each thumbnail (by its frame) are kept; the oldest videos are forgotten first.
"""

import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

from continuous_learning.core.storage import JsonObject
from continuous_learning.data.importing.video_ingest import VideoInfo

MOST_VIDEOS = 16  # videos whose probe and thumbnails are kept
MOST_THUMBS = 120  # thumbnails kept per video


@dataclass(frozen=True)
class VideoKey:
    """A video as it is on disk now.

    Attributes:
        path: the absolute path.
        size: its size in bytes.
        mtime_ns: the time it was last changed, in nanoseconds.
    """

    path: str
    size: int
    mtime_ns: int


@dataclass
class VideoEntry:
    """What was read of one video.

    Attributes:
        info: the probe, or None until it is read.
        thumbs: the thumbnails read so far, by frame, oldest first.
        pooled: whether the thumbnails spread over the whole video were read.
    """

    info: VideoInfo | None = None
    thumbs: OrderedDict[int, JsonObject] = field(default_factory=OrderedDict)
    pooled: bool = False


def video_key(video: Path) -> VideoKey:
    """Know a video by its path, size and last change.

    Args:
        video: the video (it exists).

    Returns:
        The key.
    """
    stat = video.stat()
    return VideoKey(str(video.resolve()), stat.st_size, stat.st_mtime_ns)


class VideoCache:
    """The probes and thumbnails of the last videos read; safe to use from several threads."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.entries: OrderedDict[VideoKey, VideoEntry] = OrderedDict()

    def entry(self, key: VideoKey) -> VideoEntry:
        """Give the entry of a video, made if new, as the most recent; the caller holds the lock.

        Args:
            key: the video.

        Returns:
            Its entry.
        """
        found = self.entries.pop(key, None) or VideoEntry()
        self.entries[key] = found
        while len(self.entries) > MOST_VIDEOS:
            self.entries.popitem(last=False)
        return found

    def info(self, key: VideoKey) -> VideoInfo | None:
        """Give the probe of a video if it was read.

        Args:
            key: the video.

        Returns:
            The probe, or None.
        """
        with self.lock:
            found = self.entries.get(key)
            return found.info if found else None

    def keep_info(self, key: VideoKey, info: VideoInfo) -> None:
        """Keep the probe of a video.

        Args:
            key: the video.
            info: what the probe read.
        """
        with self.lock:
            self.entry(key).info = info

    def pooled(self, key: VideoKey) -> bool:
        """Tell whether the probe and the thumbnails spread over a whole video were read.

        Args:
            key: the video.

        Returns:
            True once ``keep_pool`` kept them.
        """
        with self.lock:
            found = self.entries.get(key)
            return found is not None and found.pooled and found.info is not None

    def keep_pool(self, key: VideoKey, info: VideoInfo, thumbs: list[JsonObject]) -> None:
        """Keep the probe of a video and the thumbnails spread over all of it.

        Args:
            key: the video.
            info: what the probe read.
            thumbs: ``{frame, time, image}`` each.
        """
        self.keep_thumbs(key, thumbs)
        with self.lock:
            found = self.entry(key)
            found.info = info
            found.pooled = True

    def thumbs(self, key: VideoKey, frames: list[int] | None = None) -> dict[int, JsonObject]:
        """Give the thumbnails already read, all of them or those among some frames.

        Args:
            key: the video.
            frames: the frames wanted, or None for every frame read.

        Returns:
            The thumbnails found, by frame.
        """
        with self.lock:
            found = self.entries.get(key)
            if found is None:
                return {}
            if frames is None:
                return dict(found.thumbs)
            return {frame: found.thumbs[frame] for frame in frames if frame in found.thumbs}

    def keep_thumbs(self, key: VideoKey, thumbs: list[JsonObject]) -> None:
        """Keep thumbnails of a video; the oldest go when there are too many.

        Args:
            key: the video.
            thumbs: ``{frame, time, image}`` each.
        """
        with self.lock:
            kept = self.entry(key).thumbs
            for thumb in thumbs:
                kept[int(thumb["frame"])] = thumb
            while len(kept) > MOST_THUMBS:
                kept.popitem(last=False)

    def clear(self) -> None:
        """Forget every video."""
        with self.lock:
            self.entries.clear()


CACHE = VideoCache()
