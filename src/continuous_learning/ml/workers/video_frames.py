"""The video worker: reads a video with OpenCV (the ``video`` extra) in the ML Python.

Three operations:

- ``probe``: the frame rate, the number of frames and the size of ``spec["inputs"]["video"]``; when the
  container does not say how many frames it has, they are counted by reading them;
- ``extract``: writes the frames ``spec["params"]["frames"]`` (in order) as JPEG files in
  ``spec["inputs"]["folder"]``, each named by the pattern ``spec["params"]["name"]`` the server sends (its
  ``{frame}`` is the frame number). A frame whose file is already there is not written again, so an import
  that goes on after a stop starts where it was. Frames close to each other are read in turn; a far one is
  reached by a seek. A frame past the real end of the video is left out. With ``spec["params"]["max_side"]``
  each frame is shrunk so that its longer side has at most that many pixels (the thumbnails of the plan).
  With ``spec["params"]["skip_similar"]`` a frame nearly equal to the last frame written is not written
  (``nearly_equal``); it is listed in ``skipped``;
- ``preview``: the probe and, in the same run, ``spec["params"]["count"]`` frames evenly spread over the whole
  video written as by ``extract`` (the thumbnails the plan picks from, read once per video).

Without OpenCV the module does not load (an ``ImportError``), the worker ends with an error and the server
says the extra is missing. Standard library, ``cv2`` and ``numpy`` (which ``cv2`` needs) only.
"""

import os
from pathlib import Path
from typing import Any

import cv2
import numpy

PHASE = "frames"
JPEG_QUALITY = 95
SEEK_GAP = 48  # frames: a frame further than this from the current one is reached by a seek
SIMILAR_SIDE = 160  # pixels of the longer side of the grey picture two frames are compared on
SIMILAR_LEVEL = 24  # a pixel of that picture changed when its grey level moved by more than this (of 255)
SIMILAR_SHARE = 0.001  # nearly equal to the last frame written: at most this share of pixels changed


class Family:
    """The video worker.

    Args:
        spec: the content of ``spec.json``.
    """

    def __init__(self, spec: dict[str, Any]) -> None:
        params: dict[str, Any] = spec.get("params") or {}
        inputs: dict[str, Any] = spec.get("inputs") or {}
        self.video = str(inputs["video"])
        self.folder = Path(str(inputs.get("folder") or "."))
        self.frames = [int(frame) for frame in params.get("frames") or []]
        self.quality = int(params.get("quality") or JPEG_QUALITY)
        self.max_side = int(params.get("max_side") or 0)
        self.name = str(params.get("name") or "")
        self.count = int(params.get("count") or 0)
        self.skip_similar = bool(params.get("skip_similar"))

    def probe(self, session: Any) -> dict[str, Any]:
        """Read the frame rate, the number of frames and the size of the video.

        Args:
            session: the protocol session.

        Returns:
            ``fps``, ``frames``, ``width`` and ``height`` (zeros when the video cannot be opened).
        """
        capture = cv2.VideoCapture(self.video)
        try:
            if not capture.isOpened():
                return {"fps": 0.0, "frames": 0, "width": 0, "height": 0}
            frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            if frames <= 0:
                frames = count_frames(capture, session)
            return {
                "fps": float(capture.get(cv2.CAP_PROP_FPS) or 0.0),
                "frames": frames,
                "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0),
                "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0),
            }
        finally:
            capture.release()

    def preview(self, session: Any) -> dict[str, Any]:
        """Probe the video and write ``count`` frames evenly spread over it.

        Args:
            session: the protocol session.

        Returns:
            What ``probe`` reads and ``written``, the frames that have a file (none when it cannot be read).
        """
        found = self.probe(session)
        self.frames = spread_frames(int(found["frames"]), self.count)
        written = self.extract(session)["written"] if found["fps"] and self.frames else []
        return {**found, "written": written}

    def extract(self, session: Any) -> dict[str, Any]:
        """Write the frames asked for as JPEG files, leaving out the nearly equal ones when asked to.

        Args:
            session: the protocol session.

        Returns:
            ``written``: the frames that have a file, in order (those of an earlier attempt included);
            ``skipped``: the frames left out as nearly equal to the last frame written before them.
        """
        self.folder.mkdir(parents=True, exist_ok=True)
        capture = cv2.VideoCapture(self.video)
        written: list[int] = []
        skipped: list[int] = []
        total = len(self.frames)
        kept = 0  # frames an earlier attempt of the job wrote
        last = Reference()
        try:
            position = 0
            for done, frame in enumerate(self.frames):
                session.progress(PHASE, done, total, kept=kept)
                if session.cancelled():
                    break
                target = self.folder / self.frame_file(frame)
                if target.is_file():
                    written.append(frame)
                    last.file = target
                    kept += 1
                    continue
                image, position = read_frame(capture, position, frame)
                if image is None:
                    break  # past the real end of the video
                if self.skip_similar and last.nearly_equal(image):
                    skipped.append(frame)
                    continue
                if self.max_side > 0:
                    image = shrink(image, self.max_side)
                write_jpeg(target, image, self.quality)
                written.append(frame)
            session.progress(PHASE, len(written) + len(skipped), total, kept=kept)
        finally:
            capture.release()
        return {"written": written, "skipped": skipped}

    def frame_file(self, frame: int) -> str:
        """Name the file of a frame with the pattern of the spec, as the server reads it.

        Args:
            frame: the frame number.

        Returns:
            The pattern ``params["name"]`` filled with the frame number.
        """
        return self.name.format(frame=frame)


class Reference:
    """The last frame written, that the next frame is compared with.

    Its grey picture (``signature``) is kept; a frame an earlier attempt wrote is only known by its file, read
    when the next frame needs it.

    Attributes:
        file: the file of a frame written by an earlier attempt whose picture is not read yet, else None.
        picture: the grey picture of the last frame written, else None.
    """

    def __init__(self) -> None:
        self.file: Path | None = None
        self.picture: Any = None

    def nearly_equal(self, image: Any) -> bool:
        """Tell whether a frame is nearly equal to the last one written; if not, it becomes the last one.

        Args:
            image: the frame (BGR), at its full size.

        Returns:
            True when it is nearly equal (it is then not written and the last frame stays as it was).
        """
        picture = signature(image)
        if self.file is not None:
            before = cv2.imread(str(self.file))
            self.picture = None if before is None else signature(before)
            self.file = None
        if self.picture is not None and nearly_equal(self.picture, picture):
            return True
        self.picture = picture
        return False


def signature(image: Any) -> Any:
    """Make the small grey picture two frames are compared on.

    Args:
        image: the frame (BGR).

    Returns:
        A grey picture whose longer side has ``SIMILAR_SIDE`` pixels (the frame keeps its proportions), as
        16-bit integers so that a difference may be negative.
    """
    height, width = image.shape[:2]
    scale = SIMILAR_SIDE / max(height, width)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    small = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    grey = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
    return numpy.asarray(grey, dtype=numpy.int16)


def nearly_equal(before: Any, after: Any) -> bool:
    """Tell whether two frames are nearly equal: almost no pixel of their grey pictures changed.

    The pictures are small and averaged (``signature``), so the noise of the camera and of the compression
    does not count; a small object that moved changes a few pixels by much, so it does.

    Args:
        before: the picture of the last frame written.
        after: the picture of the frame read.

    Returns:
        True when at most ``SIMILAR_SHARE`` of the pixels moved by more than ``SIMILAR_LEVEL`` grey levels
        (pictures of different sizes are never equal).
    """
    if before.shape != after.shape:
        return False
    changed = int(numpy.count_nonzero(numpy.abs(after - before) > SIMILAR_LEVEL))
    return bool(changed <= SIMILAR_SHARE * after.size)


def spread_frames(frames: int, count: int) -> list[int]:
    """Choose ``count`` frames evenly spread from the first to the last of a video.

    Args:
        frames: the frames of the video.
        count: how many to choose.

    Returns:
        The frames, in order, without repeats.
    """
    if frames <= 0 or count <= 0:
        return []
    if count == 1 or frames == 1:
        return [0]
    step = (frames - 1) / (count - 1)
    return sorted({round(index * step) for index in range(count)})


def count_frames(capture: Any, session: Any) -> int:
    """Count the frames of a video by reading them (the container did not say).

    Args:
        capture: the open ``cv2.VideoCapture``.
        session: the protocol session (asked whether to stop).

    Returns:
        The frames read; the capture is back at the start.
    """
    count = 0
    while not session.cancelled() and capture.grab():
        count += 1
    capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
    return count


def read_frame(capture: Any, position: int, frame: int) -> tuple[Any, int]:
    """Read one frame, reading on from the current one or seeking to it when it is far.

    Args:
        capture: the open ``cv2.VideoCapture``.
        position: the number of the next frame the capture would read.
        frame: the frame to read (not before ``position`` unless a seek is needed).

    Returns:
        The image (BGR) or None past the end, and the number of the next frame the capture would read.
    """
    if frame < position or frame - position > SEEK_GAP:
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
        position = frame
    while position < frame:
        if not capture.grab():
            return None, position
        position += 1
    ok, image = capture.read()
    if not ok or image is None:
        return None, position
    return image, position + 1


def shrink(image: Any, max_side: int) -> Any:
    """Make an image smaller so that its longer side has at most ``max_side`` pixels.

    Args:
        image: the image (BGR).
        max_side: the most pixels of the longer side.

    Returns:
        The image itself when it is already that small, else a smaller copy.
    """
    height, width = image.shape[:2]
    scale = max_side / max(height, width)
    if scale >= 1:
        return image
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def write_jpeg(target: Path, image: Any, quality: int) -> None:
    """Write a frame as a JPEG file, whole or not at all.

    Args:
        target: the file.
        image: the image (BGR).
        quality: the JPEG quality, 1 to 100.

    Raises:
        OSError: if the image could not be encoded or written.
    """
    ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise OSError(f"cannot encode frame {target.name}")
    partial = target.with_name(target.name + ".part")
    partial.write_bytes(data.tobytes())
    os.replace(partial, target)
