import os

from continuous_learning.data.importing.video_ingest import VideoInfo
from continuous_learning.ml.video import video_cache
from continuous_learning.ml.video.video_cache import VideoCache, VideoKey, video_key

INFO = VideoInfo(10.0, 30, 64, 48)


def thumb(frame):
    return {"frame": frame, "time": frame / 10, "image": "data:image/jpeg;base64,"}


def test_a_video_is_known_by_its_path_size_and_last_change(tmp_path):
    clip = tmp_path / "walk.mp4"
    clip.write_bytes(b"one")
    first = video_key(clip)
    assert first == video_key(clip) and first.size == 3
    os.utime(clip, ns=(first.mtime_ns + 10**9, first.mtime_ns + 10**9))
    assert video_key(clip) != first


def test_a_probe_kept_is_given_back_for_its_video_only():
    cache = VideoCache()
    key = VideoKey("a.mp4", 1, 1)
    assert cache.info(key) is None
    cache.keep_info(key, INFO)
    assert cache.info(key) == INFO and cache.info(VideoKey("a.mp4", 1, 2)) is None


def test_the_thumbnails_kept_are_given_by_frame_and_the_oldest_go_first(monkeypatch):
    monkeypatch.setattr(video_cache, "MOST_THUMBS", 2)
    cache = VideoCache()
    key = VideoKey("a.mp4", 1, 1)
    cache.keep_thumbs(key, [thumb(0), thumb(5), thumb(9)])
    assert sorted(cache.thumbs(key, [0, 5, 9])) == [5, 9]
    assert cache.thumbs(VideoKey("b.mp4", 1, 1), [5]) == {}


def test_the_oldest_videos_are_forgotten_and_clear_forgets_all(monkeypatch):
    monkeypatch.setattr(video_cache, "MOST_VIDEOS", 2)
    cache = VideoCache()
    keys = [VideoKey(f"{n}.mp4", 1, 1) for n in range(3)]
    for key in keys:
        cache.keep_info(key, INFO)
    assert [cache.info(key) for key in keys] == [None, INFO, INFO]
    cache.clear()
    assert cache.info(keys[2]) is None
