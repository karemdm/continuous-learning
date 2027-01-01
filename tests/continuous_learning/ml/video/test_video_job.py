import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from continuous_learning.core.errors import AppError
from continuous_learning.core.job_entry import run_dir
from continuous_learning.data.importing.video_ingest import VIDEOS_FOLDER, FramePlan, frame_file
from continuous_learning.data.media.images import Images
from continuous_learning.ml.core.runner import Outcome
from continuous_learning.ml.video import video_job
from continuous_learning.ml.video.video_cache import CACHE
from continuous_learning.projects.image_records import UPLOAD_FOLDER, VideoFrame
from continuous_learning.projects.tasks import Tasks

WAIT = 10
PROBED = {"fps": 10.0, "frames": 30, "width": 64, "height": 48}


@pytest.fixture(autouse=True)
def fresh_cache():
    CACHE.clear()
    yield
    CACHE.clear()


@pytest.fixture
def store(projects):
    return Images(projects)


@pytest.fixture
def pid(projects):
    return projects.create("Street").id


@pytest.fixture
def tasks(projects, store):
    return Tasks(projects, store)


@pytest.fixture
def video(tmp_path):
    clip = tmp_path / "walk.mp4"
    clip.write_bytes(b"not decoded: the worker is a fake")
    return clip


def devices(missing=(), ok=True):
    probe = SimpleNamespace(
        ok=ok,
        python="ml-python",
        error_params={"reason": "it did not answer"},
        missing=lambda modules: [name for name in modules if name in missing],
    )
    return SimpleNamespace(python=Path(sys.executable), get=lambda refresh=False: probe)


class FakeWorker:
    """Stands in for ``run_worker``: the probe answers ``PROBED``; extract writes a picture per frame."""

    def __init__(self, make_image, cancelled=False, written=None, cancel_with=None, skipped=()):
        self.make_image = make_image
        self.skipped = list(skipped)
        self.params = []
        self.cancel_with = cancel_with  # a queue: the job is cancelled once the probe answered
        self.cancelled = cancelled
        self.written = written
        self.ops = []
        self.phases = []

    def __call__(self, python, spec, folder, context, phase="load"):
        self.ops.append(spec["op"])
        self.phases.append(phase)
        assert spec["worker"] == str(video_job.WORKER) and spec["inputs"]["video"].endswith("walk.mp4")
        if spec["op"] == "probe":
            if self.cancel_with is not None:
                self.cancel_with.cancel(context.job_id)
            return Outcome(dict(PROBED), cancelled=False)
        self.params.append(spec["params"])
        frames = spec["params"]["frames"] if self.written is None else self.written
        frames = [frame for frame in frames if frame not in self.skipped]
        out = Path(spec["inputs"]["folder"])
        for frame in frames:
            self.make_image(out / frame_file(frame), seed=frame)
        return Outcome({"written": frames, "skipped": self.skipped}, cancelled=self.cancelled)


def test_the_frames_of_a_video_become_images_of_a_task_with_their_origin(
    queue, store, tasks, pid, video, make_image, monkeypatch
):
    worker = FakeWorker(make_image)
    monkeypatch.setattr(video_job, "run_worker", worker)
    target = tasks.target(pid, name="Walk", job_size=None)
    job = video_job.submit_import_video(queue, store, devices(), pid, video, FramePlan(), target)
    assert (
        job.kind == "import_images" and job.params["source"] == "video" and job.params["name"] == "walk.mp4"
    )
    ended = queue.wait(job.id, WAIT)
    assert ended.state == "done", ended.error_code
    assert worker.ops == ["probe", "extract"] and worker.phases == ["video", "video"]  # no model loads
    assert worker.params[-1]["skip_similar"] is True  # nearly equal frames are skipped by default
    assert ended.result["counts"]["added"] == 3
    assert ended.result["task"] == {"id": 1, "name": "Walk", "images": 3, "open": False}
    video_id = ended.result["video"]["id"]
    assert ended.result["video"] == {
        "id": video_id,
        "name": "walk.mp4",
        "fps": 10.0,
        "frames": 30,
        "duration": 3.0,
        "width": 64,
        "height": 48,
        "taken": 3,
        "skipped": 0,
    }
    records = sorted(store.load(pid).values(), key=lambda record: record.name)
    assert [record.name for record in records] == [
        "walk_f0000000.jpg",
        "walk_f0000010.jpg",
        "walk_f0000020.jpg",
    ]
    assert {record.group for record in records} == {f"video:{video_id}"}
    assert records[1].video == VideoFrame(video_id, 10, 1.0)
    kept = store.projects.path_of(pid) / VIDEOS_FOLDER
    assert (kept / f"{video_id}.mp4").read_bytes() == video.read_bytes()
    assert json.loads((kept / f"{video_id}.json").read_text(encoding="utf-8"))["taken"] == 3


def test_a_video_cancelled_while_its_frames_are_read_imports_nothing(
    queue, store, pid, video, make_image, monkeypatch
):
    monkeypatch.setattr(video_job, "run_worker", FakeWorker(make_image, cancelled=True))
    ended = queue.wait(
        video_job.submit_import_video(queue, store, devices(), pid, video, FramePlan()).id, WAIT
    )
    assert ended.result["cancelled"] is True and ended.result["counts"]["added"] == 0
    assert store.load(pid) == {}


def test_a_video_cancelled_while_it_is_probed_reads_no_frame(
    queue, store, pid, video, make_image, monkeypatch
):
    worker = FakeWorker(make_image, cancel_with=queue)
    monkeypatch.setattr(video_job, "run_worker", worker)
    ended = queue.wait(
        video_job.submit_import_video(queue, store, devices(), pid, video, FramePlan()).id, WAIT
    )
    assert ended.state == "cancelled" and worker.ops == ["probe"]
    assert store.load(pid) == {}


def test_a_video_moved_away_fails_naming_it_and_keeps_its_frames_for_resume(
    queue, store, pid, video, make_image, monkeypatch
):
    worker = FakeWorker(make_image)
    monkeypatch.setattr(video_job, "run_worker", worker)
    with queue.hold():
        job = video_job.submit_import_video(queue, store, devices(), pid, video, FramePlan())
        frames = run_dir(store.projects.workspace.root, job.id) / video_job.FRAMES_FOLDER
        make_image(frames / frame_file(0), seed=0)  # read by an earlier attempt
        video.unlink()
    ended = queue.wait(job.id, WAIT)
    assert (ended.state, ended.error_code, ended.error_params) == (
        "failed",
        "video_missing",
        {"name": "walk.mp4"},
    )
    assert ended.resumable is True and worker.ops == []
    assert (frames / frame_file(0)).is_file()


def test_a_video_with_no_frame_read_fails_as_not_readable(queue, store, pid, video, make_image, monkeypatch):
    monkeypatch.setattr(video_job, "run_worker", FakeWorker(make_image, written=[]))
    ended = queue.wait(
        video_job.submit_import_video(queue, store, devices(), pid, video, FramePlan()).id, WAIT
    )
    assert ended.state == "failed" and ended.error_code == "video_not_readable"


def test_without_the_video_extra_nothing_is_queued(queue, store, pid, video):
    with pytest.raises(AppError) as raised:
        video_job.submit_import_video(queue, store, devices(missing=("cv2",)), pid, video, FramePlan())
    assert raised.value.code == "video_extra_missing"


def test_an_ml_python_that_does_not_answer_is_not_told_as_a_missing_extra(queue, store, pid, video):
    with pytest.raises(AppError) as raised:
        video_job.submit_import_video(queue, store, devices(ok=False), pid, video, FramePlan())
    assert raised.value.code == "ml_python_unavailable"


def test_a_worker_that_cannot_load_opencv_says_the_extra_is_missing():
    missing = AppError("worker_error", {"error": "ModuleNotFoundError"})
    assert video_job.worker_failure(missing).code == "video_extra_missing"
    other = AppError("worker_error", {"error": "ValueError"})
    assert video_job.worker_failure(other) is other


def test_a_probe_for_a_request_runs_in_a_folder_it_removes(store, video, make_image, monkeypatch):
    folders = []

    def probe_only(python, spec, folder, context, phase="load"):
        folders.append(folder)
        assert not context.cancelled()
        context.progress(0, 1)
        return Outcome(dict(PROBED), cancelled=False)

    monkeypatch.setattr(video_job, "run_worker", probe_only)
    info = video_job.probe_video(store, devices(), video)
    assert (info.fps, info.frames, info.width, info.height) == (10.0, 30, 64, 48)
    assert folders[0].parent == store.projects.workspace.root / UPLOAD_FOLDER and not folders[0].exists()


def test_thumbnails_are_small_frames_read_in_a_folder_that_is_removed(store, video, make_image, monkeypatch):
    seen = []

    def extract(python, spec, folder, context):
        seen.append((folder, spec["op"], spec["params"]))
        out = Path(spec["inputs"]["folder"])
        for frame in spec["params"]["frames"][:2]:  # the third is past the real end
            make_image(out / frame_file(frame), seed=frame)
        return Outcome({"written": spec["params"]["frames"][:2]}, cancelled=False)

    monkeypatch.setattr(video_job, "run_worker", extract)
    thumbs = video_job.video_thumbs(store, devices(), video, 10.0, [0, 15, 29])
    folder, op, params = seen[0]
    assert op == "extract" and params["max_side"] == video_job.THUMB_SIDE and params["frames"] == [0, 15, 29]
    assert not folder.exists()
    assert [(item["frame"], item["time"]) for item in thumbs] == [(0, 0.0), (15, 1.5)]
    assert thumbs[0]["image"].startswith("data:image/jpeg;base64,")


def test_a_probe_that_reads_no_frame_rate_is_refused(store, video, monkeypatch):
    monkeypatch.setattr(
        video_job, "run_worker", lambda *args, **kwargs: Outcome({"fps": 0, "frames": 0}, cancelled=False)
    )
    with pytest.raises(AppError) as raised:
        video_job.probe_video(store, devices(), video)
    assert raised.value.code == "video_not_readable"


def test_the_frames_skipped_as_nearly_equal_are_counted_and_kept_with_the_video(
    queue, store, pid, video, make_image, monkeypatch
):
    worker = FakeWorker(make_image, skipped=[10])
    monkeypatch.setattr(video_job, "run_worker", worker)
    job = video_job.submit_import_video(queue, store, devices(), pid, video, FramePlan(), None)
    ended = queue.wait(job.id, WAIT)
    assert ended.result["counts"]["added"] == 2
    assert ended.result["video"]["taken"] == 2 and ended.result["video"]["skipped"] == 1
    video_id = ended.result["video"]["id"]
    kept = store.projects.path_of(pid) / VIDEOS_FOLDER / f"{video_id}.json"
    assert json.loads(kept.read_text(encoding="utf-8"))["skipped"] == 1


def test_a_plan_that_keeps_every_frame_asks_the_worker_to_skip_none(
    queue, store, pid, video, make_image, monkeypatch
):
    worker = FakeWorker(make_image)
    monkeypatch.setattr(video_job, "run_worker", worker)
    plan = FramePlan(skip_similar=False)
    ended = queue.wait(video_job.submit_import_video(queue, store, devices(), pid, video, plan).id, WAIT)
    assert ended.state == "done" and worker.params[-1]["skip_similar"] is False


def test_an_import_still_waiting_is_queued_again_with_its_video_plan_and_task(
    queue, store, tasks, pid, video, make_image, monkeypatch
):
    monkeypatch.setattr(video_job, "run_worker", FakeWorker(make_image))
    target = tasks.target(pid, name="Walk", job_size=2)
    plan = FramePlan(every_frames=15)
    with queue.hold():
        job = video_job.submit_import_video(queue, store, devices(), pid, video, plan, target)
        queue.cancel(job.id)
    stored = json.loads((queue.workspace.root / "queue.json").read_text(encoding="utf-8"))["jobs"][-1]
    assert stored["resume"]["name"] == video_job.RESUME_VIDEO
    again = video_job.resume_import_video(queue, store, devices(), tasks, **stored["resume"]["args"])
    assert again.params == job.params
    ended = queue.wait(again.id, WAIT)
    assert ended.result["counts"]["added"] == 2 and ended.result["task"]["name"] == "Walk"


def test_a_video_is_probed_once_until_it_changes(store, video, make_image, monkeypatch):
    worker = FakeWorker(make_image)
    monkeypatch.setattr(video_job, "run_worker", worker)
    first = video_job.probe_video(store, devices(), video)
    assert video_job.probe_video(store, devices(), video) == first and worker.ops == ["probe"]
    video.write_bytes(b"another video at the same path")
    video_job.probe_video(store, devices(), video)
    assert worker.ops == ["probe", "probe"]


def test_only_the_thumbnails_not_read_before_are_read(store, video, make_image, monkeypatch):
    asked = []

    def extract(python, spec, folder, context):
        asked.append(spec["params"]["frames"])
        out = Path(spec["inputs"]["folder"])
        for frame in spec["params"]["frames"]:
            make_image(out / frame_file(frame), seed=frame)
        return Outcome({"written": spec["params"]["frames"]}, cancelled=False)

    monkeypatch.setattr(video_job, "run_worker", extract)
    video_job.video_thumbs(store, devices(), video, 10.0, [0, 10, 20])
    thumbs = video_job.video_thumbs(store, devices(), video, 10.0, [0, 5, 20])
    assert [item["frame"] for item in thumbs] == [0, 5, 20]
    video_job.video_thumbs(store, devices(), video, 10.0, [5, 10])
    assert asked == [[0, 10, 20], [5]]


def test_the_import_reuses_the_probe_of_the_plan(queue, store, pid, video, make_image, monkeypatch):
    worker = FakeWorker(make_image)
    monkeypatch.setattr(video_job, "run_worker", worker)
    video_job.probe_video(store, devices(), video)
    ended = queue.wait(
        video_job.submit_import_video(queue, store, devices(), pid, video, FramePlan()).id, WAIT
    )
    assert ended.state == "done" and worker.ops == ["probe", "extract"]


def preview_worker(make_image, ops):
    def run(python, spec, folder, context, phase="load"):
        ops.append(spec["op"])
        frames = [0, 10, 20, 29] if spec["op"] == "preview" else spec["params"]["frames"]
        for frame in frames:
            make_image(Path(spec["inputs"]["folder"]) / frame_file(frame), seed=frame)
        return Outcome({**PROBED, "written": frames}, cancelled=False)

    return run


def test_a_preview_probes_and_reads_thumbnails_once_per_video(store, video, make_image, monkeypatch):
    ops = []
    monkeypatch.setattr(video_job, "run_worker", preview_worker(make_image, ops))
    info = video_job.preview_video(store, devices(), video)
    assert video_job.preview_video(store, devices(), video) == info and ops == ["preview"]
    assert video_job.probe_video(store, devices(), video) == info and ops == ["preview"]
    assert sorted(CACHE.thumbs(video_job.video_key(video))) == [0, 10, 20, 29]


def test_a_plan_shows_thumbnails_read_before_and_reads_frames_only_for_a_short_part(
    store, video, make_image, monkeypatch
):
    ops = []
    monkeypatch.setattr(video_job, "run_worker", preview_worker(make_image, ops))
    info = video_job.preview_video(store, devices(), video)
    shown = video_job.plan_thumbs(store, devices(), video, info, list(range(0, 30, 2)), 3)
    assert [item["frame"] for item in shown] == [0, 10, 20] and ops == ["preview"]
    short = video_job.plan_thumbs(store, devices(), video, info, [11, 12, 13, 14], 3)
    assert [item["frame"] for item in short] == [11, 13, 14] and ops == ["preview", "extract"]
    video_job.plan_thumbs(store, devices(), video, info, [11, 12, 13, 14], 3)
    assert ops == ["preview", "extract"]


def refusing(code, **params):
    def run(*args, **kwargs):
        raise AppError(code, params)

    return run


@pytest.mark.parametrize("stage", ["probe", "preview", "extract"])
def test_a_worker_that_fails_in_a_stage_of_a_request_surfaces_its_error(store, video, monkeypatch, stage):
    monkeypatch.setattr(video_job, "run_worker", refusing("worker_error", error="boom"))
    calls = {
        "probe": lambda: video_job.probe_video(store, devices(), video),
        "preview": lambda: video_job.preview_video(store, devices(), video),
        "extract": lambda: video_job.video_thumbs(store, devices(), video, 10.0, [0, 5]),
    }
    with pytest.raises(AppError) as raised:
        calls[stage]()
    assert raised.value.code == "worker_error" and raised.value.params == {"error": "boom"}


def test_a_worker_that_cannot_import_opencv_in_a_request_says_the_extra_is_missing(store, video, monkeypatch):
    missing = refusing("worker_error", error=video_job.MISSING_MODULE)
    monkeypatch.setattr(video_job, "run_worker", missing)
    with pytest.raises(AppError) as raised:
        video_job.video_thumbs(store, devices(), video, 10.0, [0])
    assert raised.value.code == video_job.VideoExtraMissing().code


@pytest.mark.parametrize("stage", ["probe", "extract"])
def test_a_job_whose_worker_fails_ends_failed_with_its_error(queue, store, pid, video, monkeypatch, stage):
    def worker(python, spec, folder, context, phase="load"):
        if spec["op"] == stage:
            raise AppError("worker_error", {"error": "boom"})
        return Outcome(dict(PROBED), cancelled=False)

    monkeypatch.setattr(video_job, "run_worker", worker)
    ended = queue.wait(
        video_job.submit_import_video(queue, store, devices(), pid, video, FramePlan()).id, WAIT
    )
    assert (ended.state, ended.error_code) == ("failed", "worker_error")
    assert store.load(pid) == {}


def test_a_video_cancelled_after_it_is_announced_reads_no_frame(
    queue, store, pid, video, make_image, monkeypatch
):
    worker = FakeWorker(make_image)
    monkeypatch.setattr(video_job, "run_worker", worker)
    job_ids = []

    def hash_and_cancel(path):
        queue.cancel(job_ids[0])
        return "abc123"

    monkeypatch.setattr(video_job, "hash_file", hash_and_cancel)
    with queue.hold():
        job = video_job.submit_import_video(queue, store, devices(), pid, video, FramePlan())
        job_ids.append(job.id)
    ended = queue.wait(job.id, WAIT)
    assert ended.state == "cancelled" and worker.ops == ["probe"]
