"""Tests of the cut of the videos of a project into segments with a gap between two of them."""

import pytest

from continuous_learning.core.errors_projects import DamagedFile
from continuous_learning.core.storage import write_json
from continuous_learning.data.video_segments import (
    SEGMENTS,
    WHOLE_VIDEOS_MIN,
    FramePlace,
    cut_video,
    is_cut,
    same_video_count,
    segment_videos,
    video_frames,
)
from continuous_learning.projects.image_records import IMAGES_FILE, gap_sides, is_gap_group


def places(videos, frames):
    """``frames`` frames of each of ``videos`` videos, named ``v<video>f<frame>``, listed out of order."""
    return {
        f"v{video}f{frame:03}": FramePlace(f"video:v{video}", frame * 10, frame / 3)
        for video in range(videos)
        for frame in reversed(range(frames))
    }


def test_a_single_video_is_cut_into_contiguous_segments_with_a_gap_between_two():
    groups = segment_videos(places(1, 100))
    order = [groups[f"v0f{frame:03}"] for frame in range(100)]
    segments = [group for group in dict.fromkeys(order) if not is_gap_group(group)]
    gaps = [group for group in dict.fromkeys(order) if is_gap_group(group)]
    assert len(segments) == SEGMENTS and len(gaps) == SEGMENTS - 1
    assert segments[0] == "video:v0#0" and gaps[0] == "video:v0#0|video:v0#1"
    assert all(order.count(gap) == 2 for gap in gaps)  # 2% of 100 frames
    # each part is contiguous and every gap lies between the two segments it names
    runs = [group for number, group in enumerate(order) if number == 0 or order[number - 1] != group]
    assert len(runs) == len(set(runs)) == 2 * SEGMENTS - 1
    assert all(gap_sides(runs[n]) == (runs[n - 1], runs[n + 1]) for n in range(1, len(runs), 2))


def test_the_frames_are_cut_in_the_order_of_their_number():
    frames = {"b": FramePlace("video:v", 1, 0.0), "a": FramePlace("video:v", 2, 0.0)}
    frames |= {f"z{n}": FramePlace("video:v", 3 + n, 0.0) for n in range(8)}
    groups = segment_videos(frames)
    assert groups["b"] == groups["a"] == "video:v#0"
    assert groups["z7"] == "video:v#2"


def test_enough_videos_stay_whole_and_a_short_video_is_not_cut():
    many = places(WHOLE_VIDEOS_MIN, 30)
    assert segment_videos(many) == {image_id: place.group for image_id, place in many.items()}
    assert cut_video("video:v", ["a", "b", "c", "d"]) == dict.fromkeys("abcd", "video:v")
    assert set(cut_video("video:v", ["a", "b", "c", "d", "e"]).values()) == {
        "video:v#0",
        "video:v#0|video:v#1",
        "video:v#1",
    }


def test_the_frames_measured_on_a_segment_are_counted_not_the_gaps():
    groups = {"a": "video:v#0", "b": "video:v#0|video:v#1", "c": "video:w", "d": "near:d"}
    assert [is_cut(groups[key]) for key in "abcd"] == [True, True, False, False]
    assert same_video_count(["a", "b", "c", "d", "e"], groups) == 1


def test_video_frames_read_the_place_of_each_frame(tmp_path):
    entry = {"name": "x.jpg", "ext": ".jpg", "bytes": 1, "w": 1, "h": 1, "added": ""}
    images = {
        "f1": {**entry, "group": "video:v", "video": "v", "frame": 30, "time": 1.0},
        "f2": {**entry, "group": "video:v"},
        "u": {**entry, "group": "up"},
    }
    assert video_frames(tmp_path) == {}
    write_json(tmp_path / IMAGES_FILE, {"format_version": 1, "images": images})
    assert video_frames(tmp_path) == {
        "f1": FramePlace("video:v", 30, 1.0),
        "f2": FramePlace("video:v", 0, 0.0),
    }
    images["f2"]["frame"] = "x"
    write_json(tmp_path / IMAGES_FILE, {"format_version": 1, "images": images})
    with pytest.raises(DamagedFile):
        video_frames(tmp_path)
