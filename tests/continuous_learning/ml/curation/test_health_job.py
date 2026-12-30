import threading
import time
from functools import partial
from types import SimpleNamespace

import numpy as np
from PIL import Image

from continuous_learning.core.queue_file import QUEUE_FILE, read_queue
from continuous_learning.core.restart import Resume
from continuous_learning.ml.curation import health_job
from continuous_learning.ml.curation.health import read_health, write_health
from continuous_learning.ml.curation.health_job import HEALTH_JOB, run_health, submit_health


def world(tmp_path, count=3):
    folder = tmp_path / "project"
    folder.mkdir()
    records = {}
    for number in range(count):
        path = tmp_path / f"{number}.png"
        Image.fromarray(np.random.default_rng(number).integers(0, 255, (40, 50, 3), dtype=np.uint8)).save(
            path
        )
        records[f"id{number}"] = SimpleNamespace(extension=".png", path=path)
    images = SimpleNamespace(
        projects=SimpleNamespace(path_of=lambda _: folder, get=lambda _: None),
        load=lambda _: records,
        original_path=lambda image_id, _ext: records[image_id].path,
    )
    return images, folder


class Context:
    def __init__(self, stop_after=None, heavy=False):
        self.seen = []
        self.stop_after = stop_after
        self.heavy = heavy

    def device_busy(self):
        return self.heavy

    def cancelled(self):
        return self.stop_after is not None and len(self.seen) >= self.stop_after

    def progress(self, done, total, unit="items", kept=0):
        self.seen.append((done, total, unit, kept))


def test_the_job_measures_each_new_image_once(tmp_path):
    images, folder = world(tmp_path)
    context = Context()
    assert run_health(images, "p1", context) == {"measured": 3, "total": 3, "cancelled": False}
    assert context.seen[-1] == (3, 3, "images", 0) and set(read_health(folder)) == {"id0", "id1", "id2"}
    again = run_health(images, "p1", Context())
    assert again["measured"] == 0
    older = read_health(folder)
    older["id1"].pop("version")  # measured by an older rule: measured again, once
    write_health(folder, older)
    assert run_health(images, "p1", Context())["measured"] == 1
    assert run_health(images, "p1", Context())["measured"] == 0


def test_a_cancelled_run_keeps_what_it_measured_and_the_rerun_finishes(tmp_path):
    images, folder = world(tmp_path)
    cut = run_health(images, "p1", Context(stop_after=1))
    assert cut == {"measured": 1, "total": 3, "cancelled": True} and len(read_health(folder)) == 1
    rest = Context()
    assert run_health(images, "p1", rest)["measured"] == 2
    assert rest.seen == [(2, 3, "images", 1), (3, 3, "images", 1)]  # the image measured before is kept


def test_a_big_run_saves_about_twenty_times_not_every_fifty_images(tmp_path, monkeypatch):
    records = {f"id{number}": SimpleNamespace(extension=".png") for number in range(5000)}
    images = SimpleNamespace(
        projects=SimpleNamespace(path_of=lambda _: tmp_path),
        load=lambda _: records,
        original_path=lambda image_id, _ext: image_id,
    )
    saved = []
    monkeypatch.setattr(health_job, "measure_image", lambda path, image_id: {"readable": False})
    monkeypatch.setattr(health_job, "read_health", lambda _: {})
    monkeypatch.setattr(health_job, "write_health", lambda folder, measures: saved.append(len(measures)))
    assert run_health(images, "p1", Context())["measured"] == 5000
    assert saved == [250 * step for step in range(1, 21)]  # every 250; the last one is saved once


def measured_together(monkeypatch, tmp_path, context):
    """Run a job over 12 images whose measuring waits a moment, and give how many ran at once at most."""
    records = {f"id{number}": SimpleNamespace(extension=".png") for number in range(12)}
    images = SimpleNamespace(
        projects=SimpleNamespace(path_of=lambda _: tmp_path),
        load=lambda _: records,
        original_path=lambda image_id, _ext: image_id,
    )
    lock, state = threading.Lock(), {"now": 0, "peak": 0}

    def slow(path, image_id):
        with lock:
            state["now"] += 1
            state["peak"] = max(state["peak"], state["now"])
        time.sleep(0.02)
        with lock:
            state["now"] -= 1
        return {"readable": True, "id": image_id}

    monkeypatch.setattr(health_job, "measure_image", slow)
    monkeypatch.setattr(health_job, "worker_count", lambda: 4)
    monkeypatch.setattr(health_job, "read_health", lambda _: {})
    written = {}
    monkeypatch.setattr(health_job, "write_health", lambda folder, measures: written.update(measures))
    assert run_health(images, "p1", context)["measured"] == 12
    assert list(written) == list(records) and all(written[key]["id"] == key for key in records)  # in order
    return state["peak"]


def test_a_few_images_are_measured_at_once_when_no_heavy_job_runs_and_one_when_it_does(tmp_path, monkeypatch):
    assert measured_together(monkeypatch, tmp_path, Context()) > 1
    assert measured_together(monkeypatch, tmp_path, Context(heavy=True)) == 1


def test_a_cancel_stops_the_pool_and_keeps_the_images_taken_so_far(tmp_path, monkeypatch):
    images, folder = world(tmp_path, count=8)
    monkeypatch.setattr(health_job, "worker_count", lambda: 4)
    context = Context(stop_after=2)
    assert run_health(images, "p1", context) == {"measured": 2, "total": 8, "cancelled": True}
    assert list(read_health(folder)) == ["id0", "id1"]


def test_two_requests_at_once_queue_one_job_that_both_follow(tmp_path, idle_queue, at_once):
    images, _ = world(tmp_path)
    jobs = at_once(idle_queue, partial(submit_health, idle_queue, images, "p1"))
    assert len(jobs) == 2 and jobs[0].id == jobs[1].id
    assert [(job.kind, job.lane) for job in idle_queue.list("p1")] == [(HEALTH_JOB, "scan")]


def test_a_job_the_app_queues_says_so_and_a_person_who_asks_meanwhile_follows_it(tmp_path, idle_queue):
    images, _ = world(tmp_path)
    by_app = submit_health(idle_queue, images, "p1", by_app=True)
    asked = submit_health(idle_queue, images, "p1")
    assert asked.id == by_app.id and by_app.params == {"by_app": 1}


def test_a_waiting_health_job_is_made_again_after_a_restart_with_what_it_was_asked(tmp_path, idle_queue):
    images, _ = world(tmp_path)
    job = submit_health(idle_queue, images, "p1", by_app=True)
    resume = read_queue(idle_queue.workspace.root / QUEUE_FILE)[0][job.id].resume
    assert resume == Resume(health_job.RESUME_HEALTH, {"project_id": "p1", "by_app": True})
    assert submit_health(idle_queue, images, **resume.args).id == job.id  # the remake follows the same work
