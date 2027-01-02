"""The MOT format (MOTChallenge ground truth): the boxes of the frames of one video, with their tracks.

Layout of a sequence (the export folder is the sequence)::

    seqinfo.ini        [Sequence] name (the video file name), imDir, frameRate, seqLength (frames), imWidth,
                       imHeight, imExt
    img1/000001.jpg    the frames, numbered from 1 in the order of the video
    gt/gt.txt          one line per box: frame,id,left,top,width,height,conf,class,visibility
    gt/labels.txt      the class names, one per line: the line n is the class n of ``gt.txt``

``frame`` counts from 1, ``id`` is the track (-1 for a box without one), the box is in pixels, ``conf`` is
1 for a box a person confirmed and 0 for a held one (MOT evaluation ignores a line with 0), ``class`` counts
from 1 and ``visibility`` is written 1. The flags of a box are not kept.

**Reading** (``scan_mot``) takes ``gt.txt``, the ``gt`` folder or the sequence folder. ``seqinfo.ini`` must
give ``seqLength`` (what the import checks against the frames of the video); ``name`` defaults to the name of
the sequence folder, and ``imWidth`` and ``imHeight`` to the size of the frames of the project. A class with
no name in ``labels.txt`` is named by its number. A line with fewer than six values or a value that is not a
number is refused (``box_invalid``), one whose track is not a whole number up to ``TRACK_MAX`` too
(``box_track_invalid``), and one on a frame the video does not have (``box_frame_outside``); the columns after
the sixth are optional (``conf`` 1 and ``class`` 1).
"""

import configparser
import math
import sys
from collections import Counter
from collections.abc import Iterator, Sequence
from pathlib import Path

from continuous_learning.core.errors_data import BoxFileNotReadable, TrackFileIncomplete
from continuous_learning.data.formats.box_scan import INVALID, Size
from continuous_learning.data.formats.boxes import PIXEL_DIGITS, number
from continuous_learning.data.formats.track_files import (
    FRAME_OUTSIDE,
    MOT,
    TRACK_INVALID,
    TrackBox,
    TrackScan,
    TrackVideo,
    check_track_size,
    used_names,
    whole_number,
)
from continuous_learning.labeling.boxes.boxes import TRACK_MAX
from continuous_learning.projects.project_models import ProjectClass

MOT_IMAGES = "img1"
MOT_GT_FOLDER = "gt"
MOT_GT = "gt/gt.txt"
MOT_LABELS = "gt/labels.txt"
MOT_SEQINFO = "seqinfo.ini"
NO_TRACK = -1
MOT_VALUES = 6  # frame, id, left, top, width, height: the values a line needs


def mot_frame_name(position: int, extension: str) -> str:
    """Name the image of a frame in ``img1``.

    Args:
        position: the place of the frame in the video, from 0.
        extension: the extension of the file, with its dot.

    Returns:
        ``000001.jpg`` for the first frame.
    """
    return f"{position + 1:06d}{extension}"


def mot_gt_text(video: TrackVideo) -> str:
    """Build ``gt/gt.txt``.

    Args:
        video: the video with the boxes of its frames.

    Returns:
        One line per box, by frame and then in the order of the boxes of the frame.
    """
    lines: list[str] = []
    for position, boxes in enumerate(video.frames):
        for box in boxes:
            left, top, width, height = (number(value, PIXEL_DIGITS) for value in video.pixels(box))
            track = NO_TRACK if box.track is None else box.track
            conf = 0 if box.held else 1
            lines.append(
                f"{position + 1},{track},{left},{top},{width},{height},{conf},{box.class_number + 1},1"
            )
    return "".join(f"{line}\n" for line in lines)


def mot_files(video: TrackVideo, classes: Sequence[ProjectClass], extension: str) -> dict[str, str]:
    """Build the text files of a MOT sequence.

    Args:
        video: the video with the boxes of its frames.
        classes: the classes of the annotation type.
        extension: the extension of the frame images, with its dot.

    Returns:
        The text of ``gt/gt.txt``, ``gt/labels.txt`` and ``seqinfo.ini``, by path.
    """
    info = {
        "name": video.name,
        "imDir": MOT_IMAGES,
        "frameRate": number(video.fps, 3),
        "seqLength": str(len(video.frames)),
        "imWidth": str(video.width),
        "imHeight": str(video.height),
        "imExt": extension,
    }
    lines = ["[Sequence]\n", *(f"{key}={value}\n" for key, value in info.items())]
    return {
        MOT_GT: mot_gt_text(video),
        MOT_LABELS: "".join(f"{item.name}\n" for item in classes),
        MOT_SEQINFO: "".join(lines),
    }


def _sequence_of(path: Path) -> tuple[Path, Path]:
    """Find ``gt.txt`` and the sequence folder from what the person chose.

    Args:
        path: ``gt.txt``, the ``gt`` folder or the sequence folder.

    Returns:
        ``gt.txt`` and the sequence folder.

    Raises:
        BoxFileNotReadable: if there is no ``gt.txt`` there.
    """
    if path.is_file():
        gt = path
    elif (path / MOT_GT).is_file():
        gt = path / MOT_GT
    elif (path / "gt.txt").is_file():
        gt = path / "gt.txt"
    else:
        raise BoxFileNotReadable(str(path))
    folder = gt.parent.parent if gt.parent.name.lower() == MOT_GT_FOLDER else gt.parent
    return gt, folder


def _read_text(path: Path) -> str:
    """Read a text file of a sequence.

    Args:
        path: the file.

    Returns:
        Its text.

    Raises:
        TrackFileTooLarge: if it is larger than ``TRACK_FILE_MAX``.
        BoxFileNotReadable: if it cannot be read or is not UTF-8 text.
    """
    check_track_size(path)
    try:
        return path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as error:
        raise BoxFileNotReadable(str(path)) from error


def _read_lines(path: Path) -> Iterator[str]:
    """Read the lines of ``gt.txt`` one by one, so the whole text is never held in memory.

    Args:
        path: the file.

    Yields:
        Each line, without its end.

    Raises:
        TrackFileTooLarge: if it is larger than ``TRACK_FILE_MAX``.
        BoxFileNotReadable: if it cannot be read or is not UTF-8 text.
    """
    check_track_size(path)
    try:
        with path.open(encoding="utf-8-sig") as handle:
            for line in handle:
                yield line.rstrip("\r\n")
    except (OSError, UnicodeDecodeError) as error:
        raise BoxFileNotReadable(str(path)) from error


def _seqinfo(folder: Path) -> tuple[str, int, Size | None]:
    """Read the name, the frame count and the size of a sequence from ``seqinfo.ini``.

    Args:
        folder: the sequence folder.

    Returns:
        The name, the number of frames and ``(width, height)`` (None when not given).

    Raises:
        TrackFileIncomplete: if there is no ``seqinfo.ini`` or it gives no positive ``seqLength``.
    """
    file = folder / MOT_SEQINFO
    info = configparser.ConfigParser(interpolation=None)
    try:
        info.read_string(_read_text(file))
        section = info["Sequence"]
        frames = int(section.get("seqLength", ""))
    except (BoxFileNotReadable, configparser.Error, KeyError, ValueError) as error:
        raise TrackFileIncomplete(str(file)) from error
    if frames <= 0:
        raise TrackFileIncomplete(str(file))
    try:
        size: Size | None = (int(section.get("imWidth", "")), int(section.get("imHeight", "")))
    except ValueError:
        size = None
    if size is not None and min(size) <= 0:
        size = None
    return section.get("name", "").strip() or folder.name, frames, size


def _labels(folder: Path) -> list[str]:
    """Read the class names of ``gt/labels.txt``.

    Args:
        folder: the sequence folder.

    Returns:
        The names by class number (the first one is class 1); empty when the file is missing.
    """
    file = folder / MOT_LABELS
    if not file.is_file():
        return []
    return [line.strip() for line in _read_text(file).splitlines()]


def _line_box(values: Sequence[str], names: Sequence[str]) -> tuple[int, TrackBox] | str:
    """Read one line of ``gt.txt``.

    Args:
        values: the values of the line.
        names: the class names by number (from 1).

    Returns:
        The place of the frame (from 0) and the box, or the reason it is refused: ``box_invalid`` when a
        value is missing or not a number, ``box_track_invalid`` when the track is not a whole number up to
        ``TRACK_MAX``.
    """
    if len(values) < MOT_VALUES:
        return INVALID
    try:
        frame = int(values[0])
        box = tuple(float(value) for value in values[2:MOT_VALUES])
        conf = float(values[6]) if len(values) > 6 and values[6].strip() else 1.0
    except ValueError:
        return INVALID
    kind = whole_number(values[7]) if len(values) > 7 and values[7].strip() else 1
    if kind is None or not all(math.isfinite(value) for value in (*box, conf)):
        return INVALID
    track = whole_number(values[1])
    if track is None or track > TRACK_MAX:
        return TRACK_INVALID
    name = names[kind - 1] if 0 < kind <= len(names) and names[kind - 1] else sys.intern(str(kind))
    left, top, width, height = box
    return frame - 1, TrackBox(name, (left, top, width, height), track if track > 0 else None, conf == 0)


def scan_mot(path: Path) -> TrackScan:
    """Read a MOT sequence (see the module).

    Args:
        path: ``gt.txt``, the ``gt`` folder or the sequence folder.

    Returns:
        The name of the video, its frame count, the size, the names and the boxes of each frame.

    Raises:
        BoxFileNotReadable: if there is no ``gt.txt`` or it cannot be read.
        TrackFileTooLarge: if a file of the sequence is larger than ``TRACK_FILE_MAX``.
        TrackFileIncomplete: if ``seqinfo.ini`` is missing or gives no frame count.
    """
    gt, folder = _sequence_of(path)
    name, frames, size = _seqinfo(folder)
    labels = _labels(folder)
    boxes: dict[int, list[TrackBox]] = {}
    refused: Counter[str] = Counter()
    for line in _read_lines(gt):
        values = [value.strip() for value in line.replace(";", ",").split(",")]
        if not any(values):
            continue
        read = _line_box(values, labels)
        if isinstance(read, str):
            refused[read] += 1
        elif not 0 <= read[0] < frames:
            refused[FRAME_OUTSIDE] += 1
        else:
            boxes.setdefault(read[0], []).append(read[1])
    declared = [label for label in labels if label]
    return TrackScan(MOT, name, frames, size, used_names(declared, boxes), boxes, dict(refused))
