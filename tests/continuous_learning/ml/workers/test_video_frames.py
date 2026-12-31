import importlib
import sys
import types

import numpy as np
import pytest

from continuous_learning.data.importing.video_ingest import frame_file
from continuous_learning.ml.video.video_job import video_spec

MODULE = "continuous_learning.ml.workers.video_frames"


class Session:
    def __init__(self, cancel_after=None):
        self.seen = []
        self.kept = []
        self.cancel_after = cancel_after

    def progress(self, phase, done, total, kept=0):
        self.seen.append((phase, done, total))
        self.kept.append(kept)

    def cancelled(self):
        return self.cancel_after is not None and len(self.seen) > self.cancel_after


class FakeCapture:
    """A video of ``frames`` frames whose pixels hold the number of the frame; it records its seeks."""

    def __init__(self, frames, counted=True, opened=True):
        self.frames = frames
        self.counted = counted
        self.opened = opened
        self.position = 0
        self.seeks = []

    def isOpened(self):  # noqa: N802 - the name of OpenCV
        return self.opened

    def get(self, prop):
        return {7: self.frames if self.counted else 0, 5: 25.0, 3: 32, 4: 24}[prop]

    def set(self, prop, value):
        self.seeks.append(value)
        self.position = value

    def grab(self):
        if self.position >= self.frames:
            return False
        self.position += 1
        return True

    def read(self):
        if self.position >= self.frames:
            return False, None
        image = np.full((2, 2, 3), self.position, dtype=np.uint8)
        self.position += 1
        return True, image

    def release(self):
        pass


def fake_cv2(capture):
    return types.SimpleNamespace(
        VideoCapture=lambda path: capture,
        CAP_PROP_FRAME_COUNT=7,
        CAP_PROP_FPS=5,
        CAP_PROP_FRAME_WIDTH=3,
        CAP_PROP_FRAME_HEIGHT=4,
        CAP_PROP_POS_FRAMES=1,
        IMWRITE_JPEG_QUALITY=1,
        INTER_AREA=3,
        resize=lambda image, size, interpolation: np.zeros((size[1], size[0], 3), np.uint8) + image[0, 0, 0],
        imencode=lambda ext, image, options: (True, np.frombuffer(bytes([int(image[0, 0, 0])]), np.uint8)),
    )


def load_worker(monkeypatch, cv2):
    monkeypatch.setitem(sys.modules, "cv2", cv2)
    monkeypatch.delitem(sys.modules, MODULE, raising=False)
    return importlib.import_module(MODULE)


def spec(tmp_path, frames=()):
    return video_spec("job", "extract", "v.mp4", tmp_path / "out", list(frames))


def test_the_probe_reads_the_rate_the_frames_and_the_size(tmp_path, monkeypatch):
    worker = load_worker(monkeypatch, fake_cv2(FakeCapture(90)))
    assert worker.Family(spec(tmp_path)).probe(Session()) == {
        "fps": 25.0,
        "frames": 90,
        "width": 32,
        "height": 24,
    }


def test_the_preview_probes_and_writes_frames_spread_over_the_whole_video(tmp_path, monkeypatch):
    worker = load_worker(monkeypatch, fake_cv2(FakeCapture(90)))
    asked = video_spec("", "preview", "v.mp4", tmp_path / "out", None, {"count": 4})
    result = worker.Family(asked).preview(Session())
    assert result == {"fps": 25.0, "frames": 90, "width": 32, "height": 24, "written": [0, 30, 59, 89]}
    assert (tmp_path / "out" / frame_file(59)).read_bytes() == bytes([59])


def test_a_preview_of_a_video_that_does_not_open_writes_nothing(tmp_path, monkeypatch):
    worker = load_worker(monkeypatch, fake_cv2(FakeCapture(90, opened=False)))
    asked = video_spec("", "preview", "v.mp4", tmp_path / "out", None, {"count": 4})
    assert worker.Family(asked).preview(Session())["written"] == []


def test_frames_are_spread_from_the_first_to_the_last_without_repeats(monkeypatch):
    worker = load_worker(monkeypatch, fake_cv2(FakeCapture(1)))
    assert worker.spread_frames(10, 4) == [0, 3, 6, 9]
    assert worker.spread_frames(3, 6) == [0, 1, 2]
    assert worker.spread_frames(1, 6) == [0] and worker.spread_frames(0, 6) == []


def test_the_probe_counts_the_frames_when_the_container_does_not_say(tmp_path, monkeypatch):
    capture = FakeCapture(12, counted=False)
    worker = load_worker(monkeypatch, fake_cv2(capture))
    assert worker.Family(spec(tmp_path)).probe(Session())["frames"] == 12
    assert capture.seeks == [0]


def test_a_video_that_does_not_open_probes_as_zeros(tmp_path, monkeypatch):
    worker = load_worker(monkeypatch, fake_cv2(FakeCapture(5, opened=False)))
    assert worker.Family(spec(tmp_path)).probe(Session()) == {
        "fps": 0.0,
        "frames": 0,
        "width": 0,
        "height": 0,
    }


def test_extract_writes_each_frame_reading_near_ones_and_seeking_far_ones(tmp_path, monkeypatch):
    capture = FakeCapture(200)
    worker = load_worker(monkeypatch, fake_cv2(capture))
    session = Session()
    result = worker.Family(spec(tmp_path, [0, 10, 150, 151])).extract(session)
    assert result == {"written": [0, 10, 150, 151]}
    folder = tmp_path / "out"
    assert sorted(path.name for path in folder.iterdir()) == [
        "f0000000.jpg",
        "f0000010.jpg",
        "f0000150.jpg",
        "f0000151.jpg",
    ]
    assert (folder / "f0000010.jpg").read_bytes() == bytes([10])
    assert (folder / "f0000150.jpg").read_bytes() == bytes([150])
    assert capture.seeks == [150]
    assert session.seen[0] == ("frames", 0, 4) and session.seen[-1] == ("frames", 4, 4)


def test_extract_writes_the_files_the_server_reads(tmp_path, monkeypatch):
    worker = load_worker(monkeypatch, fake_cv2(FakeCapture(200)))
    frames = [0, 7, 123]
    assert worker.Family(spec(tmp_path, frames)).extract(Session()) == {"written": frames}
    written = sorted(path.name for path in (tmp_path / "out").iterdir())
    assert written == [frame_file(frame) for frame in frames]


def test_extract_keeps_the_frames_already_written_and_stops_at_the_real_end(tmp_path, monkeypatch):
    worker = load_worker(monkeypatch, fake_cv2(FakeCapture(30)))
    folder = tmp_path / "out"
    folder.mkdir()
    (folder / "f0000005.jpg").write_bytes(b"kept")
    session = Session()
    result = worker.Family(spec(tmp_path, [5, 20, 40])).extract(session)
    assert result == {"written": [5, 20]} and session.kept[-1] == 1  # the frame of the earlier attempt
    assert (folder / "f0000005.jpg").read_bytes() == b"kept"
    assert not list(folder.glob("*.part"))


def test_extract_shrinks_each_frame_to_the_longer_side_asked(tmp_path, monkeypatch):
    worker = load_worker(monkeypatch, fake_cv2(FakeCapture(30)))
    wide = np.zeros((300, 400, 3), np.uint8)
    assert worker.shrink(wide, 160).shape == (120, 160, 3)
    small = np.zeros((20, 30, 3), np.uint8)
    assert worker.shrink(small, 160) is small
    found = spec(tmp_path, [3])
    found["params"]["max_side"] = 1
    assert worker.Family(found).extract(Session()) == {"written": [3]}


def test_extract_stops_when_asked(tmp_path, monkeypatch):
    worker = load_worker(monkeypatch, fake_cv2(FakeCapture(30)))
    assert worker.Family(spec(tmp_path, [1, 2, 3])).extract(Session(cancel_after=1)) == {"written": [1]}


def test_without_opencv_the_worker_does_not_load(monkeypatch):
    monkeypatch.setitem(sys.modules, "cv2", None)
    monkeypatch.delitem(sys.modules, MODULE, raising=False)
    with pytest.raises(ImportError):
        importlib.import_module(MODULE)


@pytest.mark.ml
def test_a_real_video_is_probed_and_its_frames_written(tmp_path, monkeypatch):
    cv2 = pytest.importorskip("cv2")
    video = tmp_path / "tiny.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (64, 48))
    for number in range(20):
        writer.write(np.full((48, 64, 3), number * 10, dtype=np.uint8))
    writer.release()
    monkeypatch.delitem(sys.modules, MODULE, raising=False)
    worker = importlib.import_module(MODULE)
    found = video_spec("job", "extract", video, tmp_path / "out", [0, 10, 19])
    probe = worker.Family(found).probe(Session())
    assert probe == {"fps": 10.0, "frames": 20, "width": 64, "height": 48}
    assert worker.Family(found).extract(Session()) == {"written": [0, 10, 19]}
    image = cv2.imread(str(tmp_path / "out" / "f0000010.jpg"))
    assert image.shape == (48, 64, 3) and abs(int(image.mean()) - 100) <= 3
