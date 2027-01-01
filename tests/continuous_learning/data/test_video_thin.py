from continuous_learning.data.video_thin import frames_of, thin_frames
from continuous_learning.projects.image_records import ImageRecord, VideoFrame


def frame(key, video, number):
    origin = VideoFrame(video, number, number / 10)
    return ImageRecord(key, f"{key}.jpg", (), ".jpg", "x", 1, 8, 8, "2026", f"video:{video}", video=origin)


RECORDS = {
    **{f"a{n}": frame(f"a{n}", "aaaa", n * 5) for n in range(7)},
    **{f"b{n}": frame(f"b{n}", "bbbb", n) for n in range(3)},
    "photo": ImageRecord("photo", "photo.jpg", (), ".jpg", "x", 1, 8, 8, "2026", "photos"),
}


def test_one_frame_in_n_of_each_video_is_kept_in_the_order_of_the_frames():
    chosen = ["a6", "a5", "a4", "a3", "a2", "a1", "a0", "b2", "b1", "b0"]
    thinning = thin_frames(RECORDS, chosen, 3)
    assert (thinning.videos, thinning.frames) == (2, 10)
    assert thinning.kept == ["a0", "a3", "a6", "b0"]
    assert thinning.left_out == ["a1", "a2", "a4", "a5", "b1", "b2"]


def test_images_that_are_not_frames_and_unknown_ids_are_never_left_out():
    thinning = thin_frames(RECORDS, ["photo", "gone", "a0", "a1", "a1"], 2)
    assert (thinning.videos, thinning.frames, thinning.kept, thinning.left_out) == (1, 2, ["a0"], ["a1"])
    assert thin_frames(RECORDS, ["photo"], 2).frames == 0


def test_the_frames_of_a_video_come_in_the_order_of_the_frames():
    shuffled = {key: RECORDS[key] for key in ["b2", "photo", "a1", "b0", "a0", "b1"]}
    assert frames_of(shuffled, "bbbb") == ["b0", "b1", "b2"]
    assert frames_of(shuffled, "cccc") == []
