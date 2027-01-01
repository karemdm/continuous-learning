"""Tests of ``data/formats/track_files.py``."""

from continuous_learning.data.formats.track_files import FrameBox, TrackBox, TrackScan, TrackVideo, used_names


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
