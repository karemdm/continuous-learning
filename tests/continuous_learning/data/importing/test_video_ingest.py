import errno
import json
import shutil

import pytest

from continuous_learning.core.errors import AppError
from continuous_learning.core.errors_projects import DiskFull
from continuous_learning.data.importing.video_ingest import (
    VIDEOS_FOLDER,
    FramePlan,
    VideoInfo,
    check_info,
    check_video,
    frame_candidates,
    frame_file,
    frame_numbers,
    keep_original,
    plan_summary,
    project_videos,
    read_video,
    spread,
)
from continuous_learning.projects.image_records import VideoFrame

TEN_SECONDS = VideoInfo(fps=25.0, frames=250, width=320, height=240)


def fill_the_disk(source, target, *args):
    target.write(b"0123456789")
    raise OSError(errno.ENOSPC, "No space left on device")


def test_by_default_one_frame_per_second_is_taken():
    assert frame_numbers(TEN_SECONDS, FramePlan()) == [0, 25, 50, 75, 100, 125, 150, 175, 200, 225]


def test_every_n_frames_within_a_start_and_an_end():
    plan = FramePlan(every_frames=10, start=2.0, end=3.0)
    assert frame_numbers(TEN_SECONDS, plan) == [50, 60, 70]


def test_every_x_seconds_with_a_frame_rate_that_is_not_whole():
    info = VideoInfo(fps=29.97, frames=300, width=1, height=1)
    assert frame_numbers(info, FramePlan(every_seconds=2.5)) == [0, 75, 150, 225]


def test_the_cap_spreads_the_frames_from_the_first_to_the_last():
    assert frame_numbers(TEN_SECONDS, FramePlan(every_frames=1, max_frames=3)) == [0, 124, 249]
    assert spread([4, 5, 6], 1) == [4] and spread([4, 5], 5) == [4, 5]


def test_the_work_of_a_plan_grows_with_the_frames_kept_not_with_the_step_or_the_length():
    assert frame_numbers(TEN_SECONDS, FramePlan(every_seconds=1e-7)) == list(range(250))
    endless = VideoInfo(fps=30.0, frames=10**12, width=1, height=1)
    taken = frame_numbers(endless, FramePlan(every_frames=1, max_frames=3))
    assert taken == [0, 500_000_000_000, 999_999_999_999]
    summary = plan_summary(endless, FramePlan(every_frames=1), "long.mp4")["plan"]
    assert summary["count"] == 1000 and summary["capped"] is True


@pytest.mark.parametrize(
    "plan",
    [FramePlan(start=11.0), FramePlan(start=10.0), FramePlan(start=1e308)],
)
def test_a_range_with_no_frame_is_refused(plan):
    with pytest.raises(AppError) as raised:
        frame_numbers(TEN_SECONDS, plan)
    assert raised.value.code == "video_range_empty"


def test_an_end_that_is_not_after_the_start_is_its_own_refusal():
    for plan in (FramePlan(start=3.0, end=2.0), FramePlan(start=3.0, end=3.0)):
        with pytest.raises(AppError) as raised:
            frame_numbers(TEN_SECONDS, plan)
        assert raised.value.code == "video_range_reversed"


def test_a_plan_by_frames_does_not_also_say_seconds():
    assert plan_summary(TEN_SECONDS, FramePlan(every_frames=5), "a.mp4")["plan"]["every_seconds"] is None
    assert plan_summary(TEN_SECONDS, FramePlan(), "a.mp4")["plan"]["every_seconds"] == 1.0


def test_an_end_past_the_video_is_its_end():
    assert frame_numbers(TEN_SECONDS, FramePlan(start=9.0, end=1e308)) == [225]


def test_the_plan_says_what_the_choice_takes_and_whether_the_cap_left_frames_out():
    summary = plan_summary(TEN_SECONDS, FramePlan(max_frames=4), "walk.mp4")
    assert summary["video"] == {
        "name": "walk.mp4",
        "fps": 25.0,
        "frames": 250,
        "duration": 10.0,
        "width": 320,
        "height": 240,
    }
    assert summary["plan"]["count"] == 4 and summary["plan"]["capped"] is True
    assert (summary["plan"]["first"], summary["plan"]["last"]) == (0, 225)
    assert plan_summary(TEN_SECONDS, FramePlan(), "walk.mp4")["plan"]["capped"] is False


def test_a_plan_is_read_back_from_its_json():
    plan = FramePlan(every_frames=5, start=1.5, end=4.0, max_frames=20, skip_similar=False)
    assert FramePlan.from_json(json.loads(json.dumps(plan.to_json()))) == plan
    assert FramePlan().skip_similar is True
    assert FramePlan.from_json({}) == FramePlan(skip_similar=False)  # a plan of before skips no frame


def test_a_video_path_must_be_a_file_of_a_video_type(tmp_path):
    clip = tmp_path / "clip.MP4"
    clip.write_bytes(b"x")
    assert check_video(str(clip)) == clip.resolve()
    (tmp_path / "notes.txt").write_text("x", encoding="utf-8")
    codes = []
    for name in ("missing.mp4", "notes.txt"):
        with pytest.raises(AppError) as raised:
            check_video(str(tmp_path / name))
        codes.append(raised.value.code)
    assert codes == ["file_not_found", "video_type_unsupported"]


def test_a_video_without_a_frame_rate_or_a_frame_is_not_readable():
    check_info(TEN_SECONDS, "a.mp4")
    for info in (VideoInfo(0.0, 10, 1, 1), VideoInfo(25.0, 0, 1, 1), VideoInfo(25.0, 10, 0, 0)):
        with pytest.raises(AppError) as raised:
            check_info(info, "a.mp4")
        assert raised.value.code == "video_not_readable"


def test_the_frames_become_candidates_of_the_group_of_the_video(tmp_path):
    video = tmp_path / "walk.mp4"
    found = frame_candidates(tmp_path / "frames", video, "ab" * 8, 25.0, [0, 37])
    assert [item.name for item in found] == ["walk_f0000000.jpg", "walk_f0000037.jpg"]
    assert found[1].path == tmp_path / "frames" / frame_file(37)
    assert {item.group for item in found} == {"video:" + "ab" * 8}
    assert found[1].video == VideoFrame("ab" * 8, 37, 1.48)
    assert found[1].source == str(video / "walk_f0000037.jpg")


def test_a_full_disk_during_the_copy_raises_disk_full_and_leaves_no_partial_file(tmp_path, monkeypatch):
    video = tmp_path / "walk.mp4"
    video.write_bytes(b"video bytes")
    project = tmp_path / "project"
    (project / VIDEOS_FOLDER).mkdir(parents=True)
    (project / VIDEOS_FOLDER / "other.mp4").write_bytes(b"earlier video")

    monkeypatch.setattr(shutil, "copyfileobj", fill_the_disk)
    with pytest.raises(DiskFull):
        keep_original(project, video, "cd" * 8, TEN_SECONDS, 10)
    assert [path.name for path in (project / VIDEOS_FOLDER).iterdir()] == ["other.mp4"]


def test_the_original_is_copied_once_with_what_was_read_of_it(tmp_path):
    video = tmp_path / "Walk.MP4"
    video.write_bytes(b"video bytes")
    project = tmp_path / "project"
    kept = keep_original(project, video, "cd" * 8, TEN_SECONDS, 10)
    assert kept == project / VIDEOS_FOLDER / ("cd" * 8 + ".mp4") and kept.read_bytes() == b"video bytes"
    video.write_bytes(b"changed")
    keep_original(project, video, "cd" * 8, TEN_SECONDS, 4, skipped=6)
    assert kept.read_bytes() == b"video bytes"
    data = json.loads((project / VIDEOS_FOLDER / ("cd" * 8 + ".json")).read_text(encoding="utf-8"))
    assert data["name"] == "Walk.MP4" and data["taken"] == 4 and data["fps"] == 25.0 and data["frames"] == 250
    assert data["skipped"] == 6


def test_what_was_kept_of_the_videos_of_a_project_is_read_back(tmp_path, make_image):
    clip = tmp_path / "walk.mp4"
    clip.write_bytes(b"frames")
    project = tmp_path / "project"
    keep_original(project, clip, "ab" * 8, VideoInfo(25.0, 100, 64, 48), 4)
    (project / "videos" / "broken.json").write_text("{", encoding="utf-8")
    kept = read_video(project, "ab" * 8)
    assert kept is not None and (kept["name"], kept["fps"], kept["taken"]) == ("walk.mp4", 25.0, 4)
    assert read_video(project, "../x") is None and read_video(project, "cd" * 8) is None
    assert list(project_videos(project)) == ["ab" * 8]
    assert project_videos(tmp_path / "none") == {}
