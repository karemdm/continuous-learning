"""Tests of ``data/formats/track_files.py``."""

import pytest

from continuous_learning.core.errors_data import BoxFileNotReadable, TrackFileTooLarge
from continuous_learning.data.formats import track_files
from continuous_learning.data.formats.track_files import (
    FrameBox,
    TrackBox,
    TrackScan,
    TrackVideo,
    check_track_size,
    used_names,
    whole_number,
)


def test_a_track_video_gives_a_box_in_pixels_of_its_frames():
    video = TrackVideo("clip.mp4", 200, 100, 25.0, [[]])
    assert video.pixels(FrameBox(0, (0.1, 0.2, 0.5, 0.25))) == (20.0, 20.0, 100.0, 25.0)


def test_a_track_scan_counts_its_boxes_tracks_and_names():
    boxes = {
        0: [TrackBox("car", (0, 0, 1, 1), 2), TrackBox("person", (0, 0, 1, 1))],
        3: [TrackBox("car", (0, 0, 1, 1), 1)],
    }
    scan = TrackScan("mot", "clip.mp4", 4, None, ["car", "bike", "person"], boxes)
    assert (scan.box_count, scan.tracks) == (3, [1, 2])
    assert scan.name_counts == {"car": 2, "person": 1}


def test_used_names_adds_the_names_the_boxes_use_after_those_declared():
    boxes = {1: [TrackBox("truck", (0, 0, 1, 1))], 0: [TrackBox("car", (0, 0, 1, 1))]}
    assert used_names(["car", "bike"], boxes) == ["car", "bike", "truck"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("3", 3),
        ("-1", -1),
        ("3.0", 3),
        ("1e3", 1000),
        ("1.9", None),
        ("inf", None),
        ("nan", None),
        ("x", None),
    ],
)
def test_a_whole_number_is_read_from_an_integer_or_a_decimal(text, expected):
    assert whole_number(text) == expected


def test_a_number_beyond_what_a_float_holds_exactly_is_not_a_whole_number():
    assert whole_number("1e300") is None and whole_number("9" * 5000) is None


def test_a_track_file_larger_than_the_limit_is_refused_with_the_limit(tmp_path, monkeypatch):
    file = tmp_path / "gt.txt"
    file.write_bytes(b"x" * 11)
    monkeypatch.setattr(track_files, "TRACK_FILE_MAX", 11)
    check_track_size(file)
    monkeypatch.setattr(track_files, "TRACK_FILE_MAX", 10)
    with pytest.raises(TrackFileTooLarge) as error:
        check_track_size(file)
    assert error.value.params["max_mb"] == 0
    with pytest.raises(BoxFileNotReadable):
        check_track_size(tmp_path / "missing.txt")
