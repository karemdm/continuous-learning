"""The CVAT for video 1.1 format: ``annotations.xml`` with one ``<track>`` per object of one video.

**Writing** (``cvat_video_text``). The ``<meta><task>`` gives the name of the video (``name`` and ``source``),
its frame count (``size``, ``start_frame`` 0, ``stop_frame``), ``mode`` ``interpolation``, the size of the
frames (``original_size``) and the labels. Each track of the boxes is a ``<track id label source>``, its
``id`` the track number less one; a track whose class changes on the way is cut into one ``<track>`` per
class, the later parts taking ids after every track. A box without a track is a ``<track>`` of its own
frame. Each box of a track is ``<box frame outside occluded keyframe xtl ytl xbr ybr z_order>``, the
corners in pixels: ``keyframe`` is 1 for a box a person confirmed and 0 for a held one, and a track that
leaves the video (a frame it has no box on, or its last frame before the end) gets a box with
``outside="1"`` there, so CVAT does not draw it further. ``truncated`` and ``difficult`` are attributes, as
in CVAT for images (``cvat.py``). The frames are numbered from 0 in the order of the video, and their images
go in ``images/frame_000000.jpg``...

**Reading** (``scan_cvat_video``). ``<size>`` of the ``<task>`` (or of the ``<job>``) must be there: it is
what the import checks against the frames of the video. The name is the ``source`` of the task (or of the
meta), else its ``name``; the size is ``original_size`` when given. A frame is ``(frame - start_frame) /
step`` for a ``frame_filter`` ``step=N``. A box with ``outside="1"`` is not read; ``keyframe="0"`` makes a
held box. The track of a box is the ``id`` of its ``<track>`` plus one; a track with a box on one frame only
is read without a track (a box alone). A shape that is not a ``<box>`` is refused (``box_shape``), a box with
a corner that is not a number too (``box_invalid``), one of a ``<track>`` whose ``id`` is not a whole number
or gives a track above ``TRACK_MAX`` (``box_track_invalid``), and one on a frame the video does not have
(``box_frame_outside``). A file with ``<image>`` and no ``<track>`` is CVAT for images (``cvat.py``).
"""

import math
import re
from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence
from pathlib import Path
from xml.etree import ElementTree
from xml.parsers import expat

from continuous_learning.core.errors_data import BoxFileNotReadable, BoxFileUnsupported, TrackFileIncomplete
from continuous_learning.data.formats.box_scan import DATASET_FILE_MAX, INVALID, SHAPE, Size, parse_xml
from continuous_learning.data.formats.boxes import PIXEL_DIGITS, number
from continuous_learning.data.formats.cvat import (
    cvat_attributes,
    cvat_document,
    cvat_flags,
    cvat_xml,
    declared_labels,
)
from continuous_learning.data.formats.track_files import (
    CVAT_VIDEO,
    FRAME_OUTSIDE,
    TRACK_INVALID,
    FrameBox,
    TrackBox,
    TrackScan,
    TrackVideo,
    used_names,
)
from continuous_learning.labeling.boxes.boxes import TRACK_MAX
from continuous_learning.projects.project_models import ProjectClass

CVAT_VIDEO_IMAGES = "images"
STEP = re.compile(r"step\s*=\s*(\d+)")

Run = list[tuple[int, FrameBox]]  # the boxes of one ``<track>``: (place of the frame, box), in order


def cvat_frame_name(position: int, extension: str) -> str:
    """Name the image of a frame in ``images``.

    Args:
        position: the place of the frame in the video, from 0.
        extension: the extension of the file, with its dot.

    Returns:
        ``frame_000000.jpg`` for the first frame.
    """
    return f"frame_{position:06d}{extension}"


def track_runs(video: TrackVideo) -> list[tuple[int, Run]]:
    """Cut the boxes of a video into the ``<track>`` elements of the file.

    Args:
        video: the video with the boxes of its frames.

    Returns:
        ``(id, boxes)`` of each ``<track>``: a track keeps the id of its number less one while its class
        stays; a part after a change of class, a second box of a track on a frame and a box without a track
        take the next ids after every track.
    """
    tracked: dict[int, Run] = defaultdict(list)
    alone: list[Run] = []
    for position, boxes in enumerate(video.frames):
        for box in boxes:
            run = tracked[box.track] if box.track is not None else None
            if run is None or (run and run[-1][0] == position):
                alone.append([(position, box)])
            else:
                run.append((position, box))
    found: list[tuple[int, Run]] = []
    extra: list[Run] = []
    for track in sorted(tracked):
        parts: list[Run] = []
        for position, box in tracked[track]:
            if not parts or parts[-1][-1][1].class_number != box.class_number:
                parts.append([])
            parts[-1].append((position, box))
        found.append((track - 1, parts[0]))
        extra.extend(parts[1:])
    following = max(tracked, default=0)
    found.extend((following + index, run) for index, run in enumerate([*extra, *alone]))
    return found


def _box(track: ElementTree.Element, video: TrackVideo, position: int, box: FrameBox, outside: bool) -> None:
    """Write one ``<box>`` of a ``<track>``.

    Args:
        track: the ``<track>``.
        video: the video (the size of its frames).
        position: the place of the frame.
        box: the box.
        outside: True for the box that ends the track on this frame.
    """
    left, top, width, height = video.pixels(box)
    shape = ElementTree.SubElement(
        track,
        "box",
        {
            "frame": str(position),
            "outside": "1" if outside else "0",
            "occluded": "1" if "occluded" in box.flags else "0",
            "keyframe": "0" if box.held and not outside else "1",
            "xtl": number(left, PIXEL_DIGITS),
            "ytl": number(top, PIXEL_DIGITS),
            "xbr": number(left + width, PIXEL_DIGITS),
            "ybr": number(top + height, PIXEL_DIGITS),
            "z_order": "0",
        },
    )
    cvat_attributes(shape, box.flags)


def _track(root: ElementTree.Element, video: TrackVideo, label: str, track_id: int, run: Run) -> None:
    """Write one ``<track>``: its boxes and an ``outside`` box where it leaves the video.

    Args:
        root: the ``<annotations>`` element.
        video: the video.
        label: the name of the class.
        track_id: the id of the track.
        run: its boxes, in order.
    """
    element = ElementTree.SubElement(root, "track", {"id": str(track_id), "label": label, "source": "manual"})
    for index, (position, box) in enumerate(run):
        _box(element, video, position, box, outside=False)
        following = run[index + 1][0] if index + 1 < len(run) else len(video.frames)
        if following > position + 1:
            _box(element, video, position + 1, box, outside=True)


def cvat_video_text(video: TrackVideo, classes: Sequence[ProjectClass], stamp: str) -> str:
    """Build ``annotations.xml`` (CVAT for video 1.1, see the module).

    Args:
        video: the video with the boxes of its frames.
        classes: the classes of the annotation type (the labels of the task).
        stamp: the time of the export, ISO 8601 UTC.

    Returns:
        The XML text (UTF-8 declaration, indented).
    """
    root = cvat_document(range(len(video.frames)), classes, video.name, stamp, "rectangle")
    task = root.find("./meta/task")
    if task is not None:
        mode = task.find("mode")
        if mode is not None:
            mode.text = "interpolation"
        original = ElementTree.SubElement(task, "original_size")
        ElementTree.SubElement(original, "width").text = str(video.width)
        ElementTree.SubElement(original, "height").text = str(video.height)
        ElementTree.SubElement(task, "source").text = video.name
    for track_id, run in track_runs(video):
        _track(root, video, classes[run[0][1].class_number].name, track_id, run)
    return cvat_xml(root)


def _text(parent: ElementTree.Element | None, tag: str) -> str:
    """Read the text of a child.

    Args:
        parent: the element, or None.
        tag: the path of the child.

    Returns:
        Its text without spaces around, empty when there is none.
    """
    found = None if parent is None else parent.find(tag)
    return "" if found is None or found.text is None else found.text.strip()


def _header(root: ElementTree.Element, path: Path) -> tuple[str, int, Size | None, int, int]:
    """Read what the ``<meta>`` says of the video.

    Args:
        root: the ``<annotations>`` element.
        path: the file (for the error).

    Returns:
        The name, the frame count, the size (or None), the first frame and the step between frames.

    Raises:
        TrackFileIncomplete: if no positive ``<size>`` is given, or the first frame or the step is a number
            too long to read.
    """
    meta = root.find("meta")
    task = None if meta is None else meta.find("task")
    if task is None and meta is not None:
        task = meta.find("job")
    try:
        frames = int(_text(task, "size"))
    except ValueError as error:
        raise TrackFileIncomplete(str(path)) from error
    if frames <= 0:
        raise TrackFileIncomplete(str(path))
    name = _text(task, "source") or _text(meta, "source") or _text(task, "name")
    try:
        size: Size | None = (
            int(_text(task, "original_size/width")),
            int(_text(task, "original_size/height")),
        )
    except ValueError:
        size = None
    if size is not None and min(size) <= 0:
        size = None
    first = _text(task, "start_frame")
    step = STEP.search(_text(task, "frame_filter"))
    try:
        start = int(first) if first.isascii() and first.isdigit() else 0
        every = max(1, int(step.group(1))) if step else 1
    except ValueError as error:
        raise TrackFileIncomplete(str(path)) from error
    return name, frames, size, start, every


def _shapes(root: ElementTree.Element) -> Iterator[tuple[ElementTree.Element, ElementTree.Element]]:
    """Walk the shapes of every ``<track>``.

    Args:
        root: the ``<annotations>`` element.

    Yields:
        ``(track, shape)``, in the order of the file.
    """
    for track in root.findall("track"):
        for shape in track:
            if shape.tag != "attribute":
                yield track, shape


def _read_box(shape: ElementTree.Element, track: int | None, label: str) -> TrackBox | None:
    """Read one visible ``<box>`` of a track.

    Args:
        shape: the ``<box>``.
        track: the track number, or None.
        label: the class name.

    Returns:
        The box in pixels, or None when a corner is missing or not a finite number.
    """
    try:
        left, top, right, bottom = (float(shape.attrib.get(key, "")) for key in ("xtl", "ytl", "xbr", "ybr"))
    except ValueError:
        return None
    if not all(math.isfinite(value) for value in (left, top, right, bottom)):
        return None
    held = shape.attrib.get("keyframe", "1") == "0"
    return TrackBox(label, (left, top, right - left, bottom - top), track, held, cvat_flags(shape))


def _frame_of(shape: ElementTree.Element, start: int, step: int) -> int | None:
    """Give the place in the video of the frame of a shape.

    Args:
        shape: the shape.
        start: the first frame of the task.
        step: the frames between two frames of the task.

    Returns:
        The place (may be outside the video), or None when the frame is not a number of the task.
    """
    try:
        offset = int(shape.attrib.get("frame", "")) - start
    except ValueError:
        return None
    return offset // step if offset % step == 0 else None


def _track_of(track: ElementTree.Element) -> int | None | str:
    """Read the track number of the boxes of a ``<track>``: its ``id`` plus one.

    Args:
        track: the ``<track>``.

    Returns:
        The number, None for a ``<track>`` without an ``id`` (or a negative one), or ``box_track_invalid``
        when the ``id`` is not a whole number or gives a track above ``TRACK_MAX``.
    """
    text = track.attrib.get("id", "").strip()
    if not text:
        return None
    try:
        number_of = int(text)
    except ValueError:
        return TRACK_INVALID
    if number_of < 0:
        return None
    return number_of + 1 if number_of < TRACK_MAX else TRACK_INVALID


def _alone(boxes: dict[int, list[TrackBox]]) -> dict[int, list[TrackBox]]:
    """Read a track with a box on one frame only as a box without a track.

    Args:
        boxes: the boxes of each frame.

    Returns:
        The same boxes, those of a track seen once without their track.
    """
    seen = Counter(box.track for found in boxes.values() for box in found if box.track is not None)
    return {
        position: [
            box
            if box.track is None or seen[box.track] > 1
            else TrackBox(box.name, box.box, None, box.held, box.flags)
            for box in found
        ]
        for position, found in boxes.items()
    }


def scan_cvat_video(path: Path) -> TrackScan:
    """Read a CVAT for video 1.1 file (see the module).

    Args:
        path: the XML file.

    Returns:
        The name of the video, its frame count, the size, the names and the boxes of each frame.

    Raises:
        BoxFileNotReadable: if the file is too large, cannot be read or is not CVAT XML.
        BoxFileUnsafe: if it declares a DOCTYPE or an entity.
        BoxFileUnsupported: if it has no ``<track>`` (CVAT for images).
        TrackFileIncomplete: if it gives no frame count.
    """
    try:
        if path.stat().st_size > DATASET_FILE_MAX:
            raise BoxFileNotReadable(str(path))
        root = parse_xml(path)
    except (OSError, expat.ExpatError) as error:
        raise BoxFileNotReadable(str(path)) from error
    if root.tag != "annotations":
        raise BoxFileNotReadable(str(path))
    if root.find("track") is None and root.find("image") is not None:
        raise BoxFileUnsupported(str(path))
    name, frames, size, start, step = _header(root, path)
    boxes: dict[int, list[TrackBox]] = {}
    refused: Counter[str] = Counter()
    for track, shape in _shapes(root):
        if shape.tag != "box":
            refused[SHAPE] += 1
            continue
        if shape.attrib.get("outside") == "1":
            continue
        position = _frame_of(shape, start, step)
        number_of = _track_of(track)
        box = _read_box(
            shape, None if isinstance(number_of, str) else number_of, track.attrib.get("label", "")
        )
        if position is None or box is None or not box.name:
            refused[INVALID] += 1
        elif isinstance(number_of, str):
            refused[number_of] += 1
        elif not 0 <= position < frames:
            refused[FRAME_OUTSIDE] += 1
        else:
            boxes.setdefault(position, []).append(box)
    boxes = _alone(boxes)
    return TrackScan(
        CVAT_VIDEO, name, frames, size, used_names(declared_labels(root), boxes), boxes, dict(refused)
    )
