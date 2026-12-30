import base64
import importlib.util
import io
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from continuous_learning.core.errors_ml import SamDecodeFailed, WorkerCrashed, WorkerTimeout
from continuous_learning.ml.catalog.components import Components
from continuous_learning.ml.core.runner import RUN_SCRIPT
from continuous_learning.ml.segmentation.sam import build_spec, choose
from continuous_learning.ml.segmentation.sam_helper import (
    DECODER,
    ENCODER,
    SERVE,
    Candidate,
    SamHelper,
    SamHelpers,
    best_index,
    helper_threads,
    multimask_for,
    read_candidates,
)

FAKE = {"fake": True}
PYTHON = Path(sys.executable)
WORKERS = RUN_SCRIPT.parent


def load_worker():
    """Import the worker module the way run.py does: its neighbours are on the path."""
    sys.path.insert(0, str(WORKERS))
    try:
        spec = importlib.util.spec_from_file_location("sam_adapters_for_helper", WORKERS / "_sam_adapters.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(WORKERS))
    return module


worker = load_worker()


@pytest.fixture
def choice():
    return choose(Components().get("sam21"), None, "cpu")


@pytest.fixture
def embedding(tmp_path):
    """The fake embedding of a 60 x 40 picture: a dark left half and a bright right half."""
    pixels = np.zeros((40, 60, 3), dtype=np.uint8)
    pixels[:, 30:] = 230
    path = tmp_path / "emb.npz"
    worker.write_embedding(path, worker.FakeAdapter({}).encode(pixels), (40, 60), "f16")
    return path


class Clock:
    """A clock the test moves by hand."""

    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def test_three_candidates_for_one_or_two_prompts_and_one_after():
    assert multimask_for({"points": [[1, 1, 1]]}) and multimask_for(
        {"points": [[1, 1, 1]], "box": [0, 0, 2, 2]}
    )
    assert not multimask_for({"points": [[1, 1, 1], [2, 2, 0]], "box": [0, 0, 2, 2]})
    assert not multimask_for({"points": [[1, 1, 1]] * 3})


def test_candidates_come_smallest_first_and_the_best_guess_needs_every_score(tmp_path):
    for name, width in (("a.png", 6), ("b.png", 2), ("c.png", 4)):
        pixels = np.zeros((4, 8), dtype=np.uint8)
        pixels[:, :width] = 255
        Image.fromarray(pixels).save(tmp_path / name)
    found = read_candidates(tmp_path, ["a.png", "b.png", "c.png"], [0.7, 0.9, 0.8])
    assert [item.area for item in found] == [0.25, 0.5, 0.75] and [item.iou for item in found] == [
        0.9,
        0.8,
        0.7,
    ]
    assert best_index(found) == 0
    unscored = read_candidates(tmp_path, ["a.png", "b.png"], [0.5])
    assert unscored[0].iou is None and best_index(unscored) is None and best_index([]) is None
    out = found[0].to_json()
    assert base64.b64decode(out["png"]) == (tmp_path / "b.png").read_bytes()
    assert out["iou_pred"] == 0.9 and out["area"] == 0.25
    assert Candidate(b"", 0.1, None).to_json()["iou_pred"] is None


def test_the_warm_worker_decodes_clicks_and_stops_cleanly(tmp_path, choice, embedding):
    helpers = SamHelpers(tmp_path, test=FAKE)
    try:
        found = helpers.decode(PYTHON, choice, "cpu", None, embedding, {"points": [[10, 20, 1]]})
        assert len(found) == 3 and [item.area for item in found] == sorted(item.area for item in found)
        assert best_index(found) is not None
        mask = np.asarray(Image.open(io.BytesIO(found[0].png)))
        assert mask.shape == (40, 60) and mask[:, :25].all() and not mask[:, 35:].any()
        assert helpers.running() == 1
        helper = next(iter(helpers.helpers.values()))
        one = helpers.decode(PYTHON, choice, "cpu", None, embedding, {"points": [[10, 20, 1]] * 3})
        assert len(one) == 1 and next(iter(helpers.helpers.values())) is helper  # the same worker
        assert not list(helper.folder.glob("r*"))  # the masks of each reply are removed
        with pytest.raises(SamDecodeFailed):
            helpers.decode(PYTHON, choice, "cpu", None, tmp_path / "none.npz", {"points": [[1, 1, 1]]})
        assert helpers.close() == 1 and helpers.running() == 0 and not helper.folder.exists()
    finally:
        helpers.shutdown()


def test_warm_loads_the_decoder_in_the_background_once_and_the_first_click_uses_it(
    tmp_path, choice, embedding
):
    helpers = SamHelpers(tmp_path, test=FAKE)
    try:
        assert helpers.warm(PYTHON, choice, "cpu", None) is True
        deadline = time.monotonic() + 60
        while helpers.running() == 0 and time.monotonic() < deadline:
            time.sleep(0.05)
        helper = next(iter(helpers.helpers.values()))
        assert helpers.warm(PYTHON, choice, "cpu", None) is False  # it runs or loads already
        assert helpers.decode(PYTHON, choice, "cpu", None, embedding, {"points": [[10, 20, 1]]})
        assert (
            next(iter(helpers.helpers.values())) is helper and helper.number == 1 and helpers.running() == 1
        )
    finally:
        helpers.shutdown()
    assert helpers.warm(PYTHON, choice, "cpu", None) is False  # the server stops: nothing new starts


def test_a_worker_starts_once_and_one_stopped_before_its_start_never_runs(tmp_path, choice):
    spec = {**build_spec("sam-helper", choice, "cpu", None, [], FAKE), "op": SERVE}
    helper = SamHelper(PYTHON, tmp_path / "a", spec)
    try:
        helper.warm()
        process = helper.process
        helper.warm()
        assert helper.process is process and helper.alive()
    finally:
        helper.stop()
    closed = SamHelper(PYTHON, tmp_path / "b", spec)
    closed.stop()  # the view closed before the start
    with pytest.raises(WorkerCrashed):
        closed.warm()
    assert closed.process is None


class Job:
    """The context of a job: its progress, and a cancel after some images."""

    def __init__(self, cancel_after=None):
        self.steps = []
        self.cancel_after = cancel_after

    def progress(self, done, total, unit="items", phase=None):
        self.steps.append((done, total, phase))

    def cancelled(self):
        return self.cancel_after is not None and len(self.steps) > self.cancel_after


def test_the_warm_encoder_skips_an_unreadable_image_stops_on_a_cancel_and_leaves_the_decoder_alone(
    tmp_path, choice, embedding
):
    picture = tmp_path / "pic.png"
    Image.fromarray(np.full((40, 60, 3), 90, dtype=np.uint8)).save(picture)
    todo = [
        {"id": name, "path": str(path), "out": str(tmp_path / "cache" / f"{name}.npz")}
        for name, path in (("a", picture), ("bad", tmp_path / "none.png"), ("b", picture))
    ]
    helpers = SamHelpers(tmp_path, test=FAKE)
    try:
        helpers.decode(PYTHON, choice, "cpu", None, embedding, {"points": [[10, 20, 1]]})
        job = Job()
        done = helpers.encode(PYTHON, choice, "cpu", None, todo, job)
        assert (done["encoded"], done["skipped"], done["cancelled"]) == (2, ["bad"], False)
        assert job.steps[-1] == (3, 3, "encode") and (tmp_path / "cache" / "b.npz").is_file()
        assert helpers.running() == 2  # the clicks keep their own worker
        stopped = helpers.encode(PYTHON, choice, "cpu", None, todo, Job(cancel_after=1))
        assert (stopped["encoded"], stopped["cancelled"], stopped["load_seconds"]) == (1, True, 0)
    finally:
        helpers.shutdown()


def test_an_idle_or_dead_worker_is_stopped_and_the_next_click_starts_another(tmp_path, choice, embedding):
    clock = Clock()
    helpers = SamHelpers(tmp_path, idle=60, clock=clock, test=FAKE)
    try:
        helpers.decode(PYTHON, choice, "cpu", None, embedding, {"points": [[10, 20, 1]]})
        assert helpers.reap() == 0
        clock.now = 61
        assert helpers.reap() == 1 and helpers.running() == 0
        helpers.decode(PYTHON, choice, "cpu", None, embedding, {"points": [[10, 20, 1]]})
        helper = next(iter(helpers.helpers.values()))
        assert helper.process is not None
        helper.process.kill()
        helper.process.wait()
        assert helpers.decode(PYTHON, choice, "cpu", None, embedding, {"points": [[10, 20, 1]]})
        assert next(iter(helpers.helpers.values())) is not helper
        helper = next(iter(helpers.helpers.values()))
        helper.process.kill()
        helper.process.wait()
        assert helpers.reap() == 1  # a dead worker is forgotten
    finally:
        helpers.shutdown()


def test_a_worker_that_cannot_start_or_answer_is_an_error(tmp_path, choice, embedding):
    spec = {**build_spec("sam-helper", choice, "cpu", None, [], FAKE), "op": SERVE}
    missing = SamHelper(tmp_path / "missing" / "python.exe", tmp_path / "a", spec)
    with pytest.raises(WorkerCrashed):
        missing.start()
    broken = SamHelper(PYTHON, tmp_path / "b", {**spec, "worker": str(tmp_path / "none.py")})
    with pytest.raises(Exception, match="sam21"):
        broken.start()
    assert not broken.alive()
    silent = SamHelper(PYTHON, tmp_path / "c", spec)
    with pytest.raises(WorkerTimeout):
        silent.start(timeout=0)
    assert not silent.alive() and not (tmp_path / "c").exists()
    slow = SamHelper(PYTHON, tmp_path / "d", spec)
    slow.start()
    with pytest.raises(WorkerTimeout):
        slow.decode(embedding, {"points": [[1, 1, 1]]}, True, timeout=0)
    assert not slow.alive()
    with pytest.raises(WorkerCrashed):
        slow.decode(embedding, {"points": [[1, 1, 1]]}, True)


def stubborn_helper(tmp_path, name):
    """A worker that ignores the stop line and keeps running until its tree is stopped."""
    folder = tmp_path / name
    folder.mkdir()
    helper = SamHelper(PYTHON, folder, {}, time.monotonic)
    helper.process = subprocess.Popen(
        [str(PYTHON), "-c", "import time; time.sleep(60)"], stdin=subprocess.PIPE, stdout=subprocess.PIPE
    )
    return helper


def test_shutdown_stops_every_worker_within_one_deadline(tmp_path):
    helpers = SamHelpers(tmp_path, test=FAKE)
    stubborn = [stubborn_helper(tmp_path, f"w{number}") for number in range(3)]
    for number, helper in enumerate(stubborn):
        helpers.helpers[("python", "sam21", f"v{number}", "cpu")] = helper
    processes = [helper.process for helper in stubborn]
    deadlines = []
    for helper in stubborn:
        helper.stop = lambda end, helper=helper, stop=helper.stop: deadlines.append(end) or stop(end)
    end = time.monotonic() + 0.5
    helpers.shutdown(end)
    assert deadlines == [end] * 3  # one shared deadline, not a grace of its own for each worker
    assert all(process.poll() is not None for process in processes) and helpers.running() == 0
    assert not any(helper.folder.exists() for helper in stubborn)


def test_the_warm_decoder_and_encoder_share_the_threads_of_the_processor():
    # a click must not fight the encoder of the next image for the cores
    assert helper_threads(11, DECODER) == 2 and helper_threads(11, ENCODER) == 9
    assert helper_threads(2, DECODER) == 2 and helper_threads(2, ENCODER) == 1
    assert helper_threads(1, DECODER) == 1 and helper_threads(1, ENCODER) == 1
    assert helper_threads(0, DECODER) == 0 and helper_threads(0, ENCODER) == 0  # another device sets none
