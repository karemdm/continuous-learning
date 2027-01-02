"""Tests of ``data/formats/cvat_video.py``."""

import pytest

from continuous_learning.core.errors_data import (
    BoxFileNotReadable,
    BoxFileUnsafe,
    BoxFileUnsupported,
    TrackFileIncomplete,
    TrackFileTooLarge,
)
from continuous_learning.data.formats import track_files
from continuous_learning.data.formats.box_scan import INVALID, SHAPE
from continuous_learning.data.formats.cvat_video import (
    cvat_frame_name,
    cvat_video_text,
    scan_cvat_video,
    track_runs,
)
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
CAR = FrameBox(0, (0.1, 0.2, 0.25, 0.5), track=1)


def video_of(frames):
    return TrackVideo("clip.mp4", 200, 100, 25.0, frames)


def write_xml(path, body, task="<size>4</size><source>clip.mp4</source>"):
    path.write_text(
        f'<?xml version="1.0" encoding="utf-8"?><annotations><version>1.1</version><meta><task>{task}'
        "<labels><label><name>car</name></label></labels></task></meta>"
        f"{body}</annotations>",
        encoding="utf-8",
    )
    return path


def test_a_frame_image_is_numbered_from_zero():
    assert cvat_frame_name(0, ".jpg") == "frame_000000.jpg"


def test_track_runs_cut_a_track_at_a_change_of_class_and_give_lone_boxes_their_own_track():
    other = FrameBox(1, (0.1, 0.2, 0.25, 0.5), track=1)
    video = video_of(
        [[CAR, FrameBox(1, (0, 0, 0.1, 0.1))], [CAR, CAR], [other], [FrameBox(0, (0, 0, 1, 1), track=4)]]
    )
    runs = track_runs(video)
    assert [(track_id, [position for position, _ in run]) for track_id, run in runs] == [
        (0, [0, 1]),
        (3, [3]),
        (4, [2]),
        (5, [0]),
        (6, [1]),
    ]


def test_the_file_has_the_video_the_labels_and_outside_boxes_where_a_track_leaves():
    held = FrameBox(0, (0.1, 0.2, 0.25, 0.5), track=1, held=True, flags=frozenset({"occluded", "truncated"}))
    text = cvat_video_text(video_of([[CAR], [held], [], [CAR]]), CLASSES, "2027-01-01T00:00:00+00:00")
    assert "<mode>interpolation</mode>" in text and "<source>clip.mp4</source>" in text
    assert "<size>4</size>" in text and "<width>200</width>" in text and "<stop_frame>3</stop_frame>" in text
    assert '<track id="0" label="car" source="manual">' in text
    assert '<box frame="1" outside="0" occluded="1" keyframe="0" xtl="20" ytl="20" xbr="70" ybr="70"' in text
    assert '<attribute name="truncated">true</attribute>' in text
    assert '<box frame="2" outside="1" occluded="1" keyframe="1"' in text
    assert 'frame="4"' not in text


def test_a_written_file_reads_back_with_its_tracks_held_boxes_and_flags(tmp_path):
    held = FrameBox(0, (0.1, 0.2, 0.25, 0.5), track=1, held=True, flags=frozenset({"difficult"}))
    lone = FrameBox(1, (0.5, 0.5, 0.25, 0.25), track=7)
    file = tmp_path / "annotations.xml"
    file.write_text(
        cvat_video_text(video_of([[CAR], [held], [], [CAR, lone]]), CLASSES, "now"), encoding="utf-8"
    )
    scan = scan_cvat_video(file)
    assert (scan.format, scan.video, scan.frames, scan.size) == ("cvat_video", "clip.mp4", 4, (200, 100))
    assert scan.names == ["car", "person"] and scan.refused == {}
    box = (20.0, 20.0, 50.0, 50.0)
    assert scan.boxes == {
        0: [TrackBox("car", box, 1)],
        1: [TrackBox("car", box, 1, True, frozenset({"difficult"}))],
        3: [TrackBox("car", box, 1), TrackBox("person", (100.0, 50.0, 50.0, 25.0))],
    }


def test_a_frame_filter_and_start_frame_give_the_place_of_each_frame(tmp_path):
    task = (
        "<size>3</size><name>walk.mp4</name><start_frame>10</start_frame><frame_filter>step=5</frame_filter>"
    )
    body = (
        '<track id="2" label="car"><box frame="10" xtl="1" ytl="2" xbr="3" ybr="4"/>'
        '<box frame="15" outside="1" xtl="1" ytl="2" xbr="3" ybr="4"/>'
        '<box frame="20" xtl="1" ytl="2" xbr="3" ybr="5"/><box frame="12" xtl="1" ytl="2" xbr="3" ybr="4"/>'
        '<box frame="25" xtl="1" ytl="2" xbr="3" ybr="4"/><box frame="x" xtl="1" ytl="2" xbr="3" ybr="4"/>'
        '<polygon frame="10" points="1,1;2,2;3,3"/><box frame="10" xtl="a" ytl="2" xbr="3" ybr="4"/>'
        '<box frame="10" xtl="1" ytl="2" xbr="inf" ybr="4"/></track>'
        '<track id="x" label=""><box frame="10" xtl="1" ytl="2" xbr="3" ybr="4"/></track>'
    )
    scan = scan_cvat_video(write_xml(tmp_path / "a.xml", body, task))
    assert (scan.video, scan.frames, scan.size) == ("walk.mp4", 3, None)
    assert scan.refused == {INVALID: 5, FRAME_OUTSIDE: 1, SHAPE: 1}
    assert scan.boxes == {
        0: [TrackBox("car", (1.0, 2.0, 2.0, 2.0), 3)],
        2: [TrackBox("car", (1.0, 2.0, 2.0, 3.0), 3)],
    }


def test_a_track_id_beyond_the_highest_track_is_refused_and_the_highest_is_kept(tmp_path):
    boxes = '<box frame="0" xtl="1" ytl="2" xbr="3" ybr="4"/><box frame="1" xtl="1" ytl="2" xbr="3" ybr="4"/>'
    body = "".join(
        f'<track id="{track_id}" label="car">{boxes}</track>'
        for track_id in ("9" * 30, "1000000", "1.5", "999999")
    )
    scan = scan_cvat_video(write_xml(tmp_path / "a.xml", body))
    assert scan.refused == {TRACK_INVALID: 6}
    assert scan.boxes == {position: [TrackBox("car", (1.0, 2.0, 2.0, 2.0), 1_000_000)] for position in (0, 1)}


def test_a_start_frame_that_is_not_an_ascii_number_counts_from_zero(tmp_path):
    body = '<track id="0" label="car"><box frame="1" xtl="1" ytl="2" xbr="3" ybr="4"/></track>'
    task = "<size>4</size><start_frame>\u00b2</start_frame>"
    scan = scan_cvat_video(write_xml(tmp_path / "a.xml", body, task))
    assert scan.boxes == {1: [TrackBox("car", (1.0, 2.0, 2.0, 2.0))]}


@pytest.mark.parametrize(
    "task",
    [
        f"<size>4</size><frame_filter>step={'9' * 5000}</frame_filter>",
        f"<size>4</size><start_frame>{'1' * 5000}</start_frame>",
    ],
)
def test_a_first_frame_or_step_too_long_to_read_is_an_incomplete_file(tmp_path, task):
    with pytest.raises(TrackFileIncomplete):
        scan_cvat_video(write_xml(tmp_path / "a.xml", "<track/>", task))


def test_a_job_file_reads_its_size_from_the_job(tmp_path):
    file = tmp_path / "a.xml"
    file.write_text(
        "<annotations><meta><job><size>2</size></job><source>v.avi</source></meta>"
        '<track id="0" label="car"><box frame="1" xtl="1" ytl="2" xbr="3" ybr="4"/></track></annotations>',
        encoding="utf-8",
    )
    scan = scan_cvat_video(file)
    assert (scan.video, scan.frames, scan.names) == ("v.avi", 2, ["car"])
    assert scan.boxes == {1: [TrackBox("car", (1.0, 2.0, 2.0, 2.0))]}


@pytest.mark.parametrize("task", ["<name>a</name>", "<size>0</size>", "<size>x</size>"])
def test_a_file_without_a_frame_count_is_refused(tmp_path, task):
    with pytest.raises(TrackFileIncomplete):
        scan_cvat_video(write_xml(tmp_path / "a.xml", "", task))


def test_a_file_of_images_is_unsupported_and_other_files_are_not_readable(tmp_path):
    with pytest.raises(BoxFileUnsupported):
        scan_cvat_video(write_xml(tmp_path / "a.xml", '<image id="0" name="a.jpg"/>'))
    (tmp_path / "b.xml").write_text("<annotation/>", encoding="utf-8")
    (tmp_path / "c.xml").write_text("<annotations>", encoding="utf-8")
    (tmp_path / "d.xml").write_text('<!DOCTYPE a [<!ENTITY x "y">]><annotations/>', encoding="utf-8")
    for name in ("b.xml", "c.xml", "missing.xml"):
        with pytest.raises(BoxFileNotReadable):
            scan_cvat_video(tmp_path / name)
    with pytest.raises(BoxFileUnsafe):
        scan_cvat_video(tmp_path / "d.xml")


def test_a_file_larger_than_a_track_file_is_refused_before_it_is_read(tmp_path, monkeypatch):
    file = write_xml(tmp_path / "a.xml", "")
    monkeypatch.setattr(track_files, "TRACK_FILE_MAX", file.stat().st_size - 1)
    with pytest.raises(TrackFileTooLarge):
        scan_cvat_video(file)
