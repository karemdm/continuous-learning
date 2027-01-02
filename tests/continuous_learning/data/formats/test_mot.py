"""Tests of ``data/formats/mot.py``."""

import pytest

from continuous_learning.core.errors_data import BoxFileNotReadable, TrackFileIncomplete, TrackFileTooLarge
from continuous_learning.data.formats import track_files
from continuous_learning.data.formats.box_scan import INVALID
from continuous_learning.data.formats.mot import mot_files, mot_frame_name, scan_mot
from continuous_learning.data.formats.track_files import (
    FRAME_OUTSIDE,
    TRACK_INVALID,
    FrameBox,
    TrackBox,
    TrackVideo,
)
from continuous_learning.projects.project_models import ProjectClass

CLASSES = [
    ProjectClass("c001", "car", "#ff0000", "detection"),
    ProjectClass("c002", "person", "#00ff00", "detection"),
]


def write_sequence(folder, video):
    for path, text in mot_files(video, CLASSES, ".jpg").items():
        (folder / path).parent.mkdir(parents=True, exist_ok=True)
        (folder / path).write_text(text, encoding="utf-8")
    return folder


def video_of(frames):
    return TrackVideo("clip.mp4", 200, 100, 29.97, frames)


def test_a_frame_image_is_numbered_from_one():
    assert mot_frame_name(0, ".jpg") == "000001.jpg" and mot_frame_name(41, ".png") == "000042.png"


def test_mot_files_write_one_line_per_box_the_labels_and_the_sequence():
    video = video_of(
        [
            [FrameBox(0, (0.1, 0.2, 0.25, 0.5), track=3)],
            [FrameBox(1, (0.5, 0.5, 0.1, 0.1)), FrameBox(0, (0.1, 0.2, 0.25, 0.5), track=3, held=True)],
        ]
    )
    files = mot_files(video, CLASSES, ".jpg")
    assert files["gt/gt.txt"] == "1,3,20,20,50,50,1,1,1\n2,-1,100,50,20,10,1,2,1\n2,3,20,20,50,50,0,1,1\n"
    assert files["gt/labels.txt"] == "car\nperson\n"
    assert "seqLength=2\n" in files["seqinfo.ini"] and "name=clip.mp4\n" in files["seqinfo.ini"]
    assert "frameRate=29.97\n" in files["seqinfo.ini"] and "imWidth=200\n" in files["seqinfo.ini"]


@pytest.mark.parametrize("chosen", ["", "gt", "gt/gt.txt"])
def test_a_written_sequence_reads_back_with_its_tracks_and_held_boxes(tmp_path, chosen):
    video = video_of(
        [[FrameBox(1, (0.1, 0.2, 0.25, 0.5), track=3)], [], [FrameBox(0, (0, 0, 0.5, 0.5), held=True)]]
    )
    write_sequence(tmp_path, video)
    scan = scan_mot(tmp_path / chosen if chosen else tmp_path)
    assert (scan.format, scan.video, scan.frames, scan.size) == ("mot", "clip.mp4", 3, (200, 100))
    assert scan.names == ["car", "person"] and scan.refused == {}
    assert scan.boxes == {
        0: [TrackBox("person", (20.0, 20.0, 50.0, 50.0), 3, False)],
        2: [TrackBox("car", (0.0, 0.0, 100.0, 50.0), None, True)],
    }


def test_lines_a_reader_cannot_use_are_refused_with_their_reason(tmp_path):
    write_sequence(tmp_path, video_of([[], []]))
    (tmp_path / "gt/labels.txt").unlink()
    (tmp_path / "gt/gt.txt").write_text(
        "1,1,1,2,3,4\n\n1,2,a,2,3,4\n1,2,3\n3,1,1,2,3,4\n0,1,1,2,3,4\n2,1,1,2,3,inf,1,1\n2;5;1;2;3;4;1;7;1\n",
        encoding="utf-8",
    )
    scan = scan_mot(tmp_path)
    assert scan.refused == {INVALID: 3, FRAME_OUTSIDE: 2}
    assert scan.boxes == {
        0: [TrackBox("1", (1.0, 2.0, 3.0, 4.0), 1)],
        1: [TrackBox("7", (1.0, 2.0, 3.0, 4.0), 5)],
    }
    assert scan.names == ["1", "7"]


def test_a_track_or_class_that_is_not_a_whole_number_in_range_is_refused_never_an_error(tmp_path):
    write_sequence(tmp_path, video_of([[], []]))
    (tmp_path / "gt/gt.txt").write_text(
        "1,inf,1,1,5,5,1,1,1\n1,1e300,1,1,5,5\n1,1.9,1,1,5,5\n1,1000001,1,1,5,5\n"
        "1,1,1,1,5,5,1,inf,1\n1,1,1,1,5,5,1,nan,1\n2,1000000,1,1,5,5\n2,1e3,1,1,5,5,1,2.0,1\n",
        encoding="utf-8",
    )
    scan = scan_mot(tmp_path)
    assert scan.refused == {TRACK_INVALID: 4, INVALID: 2}
    assert scan.boxes == {
        1: [TrackBox("car", (1.0, 1.0, 5.0, 5.0), 1_000_000), TrackBox("person", (1.0, 1.0, 5.0, 5.0), 1000)]
    }


def test_the_name_defaults_to_the_folder_and_a_size_that_is_not_given_is_none(tmp_path):
    sequence = tmp_path / "walk"
    (sequence / "gt").mkdir(parents=True)
    (sequence / "gt/gt.txt").write_text("", encoding="utf-8")
    (sequence / "seqinfo.ini").write_text("[Sequence]\nseqLength=5\nimWidth=0\n", encoding="utf-8")
    scan = scan_mot(sequence / "gt" / "gt.txt")
    assert (scan.video, scan.frames, scan.size, scan.boxes) == ("walk", 5, None, {})


@pytest.mark.parametrize("info", [None, "[Sequence]\nname=a\n", "[Sequence]\nseqLength=0\n", "no section"])
def test_a_sequence_without_a_frame_count_is_refused(tmp_path, info):
    (tmp_path / "gt").mkdir()
    (tmp_path / "gt/gt.txt").write_text("1,1,1,2,3,4\n", encoding="utf-8")
    if info is not None:
        (tmp_path / "seqinfo.ini").write_text(info, encoding="utf-8")
    with pytest.raises(TrackFileIncomplete):
        scan_mot(tmp_path)


def test_a_folder_without_gt_or_a_file_that_is_not_text_is_not_readable(tmp_path):
    with pytest.raises(BoxFileNotReadable):
        scan_mot(tmp_path)
    (tmp_path / "gt.txt").write_bytes(b"\xff\xfe\x00bad")
    (tmp_path / "seqinfo.ini").write_text("[Sequence]\nseqLength=2\n", encoding="utf-8")
    with pytest.raises(BoxFileNotReadable):
        scan_mot(tmp_path)


def test_the_lines_are_read_one_by_one_whatever_their_end(tmp_path):
    write_sequence(tmp_path, video_of([[], []]))
    (tmp_path / "gt/gt.txt").write_bytes(b"\xef\xbb\xbf1,1,1,2,3,4\r\n2,1,1,2,3,4\r\n\r\n")
    scan = scan_mot(tmp_path)
    assert scan.boxes == {
        0: [TrackBox("car", (1.0, 2.0, 3.0, 4.0), 1)],
        1: [TrackBox("car", (1.0, 2.0, 3.0, 4.0), 1)],
    }


def test_a_gt_file_larger_than_a_track_file_is_refused_before_it_is_read(tmp_path, monkeypatch):
    write_sequence(tmp_path, video_of([[FrameBox(0, (0.1, 0.1, 0.1, 0.1))]]))
    monkeypatch.setattr(track_files, "TRACK_FILE_MAX", (tmp_path / "gt/gt.txt").stat().st_size - 1)
    with pytest.raises(TrackFileTooLarge):
        scan_mot(tmp_path)
