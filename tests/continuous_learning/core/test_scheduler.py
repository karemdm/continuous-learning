import json
import logging
import os
import threading
import time
from functools import partial

import pytest

from continuous_learning.core import queue_file as queue_file_module
from continuous_learning.core import scheduler as scheduler_module
from continuous_learning.core.errors_install import MlEnvBusy
from continuous_learning.core.errors_jobs import (
    JobActive,
    JobFinished,
    JobNotFound,
    JobNotResumable,
    JobTwinActive,
)
from continuous_learning.core.errors_projects import DiskFull
from continuous_learning.core.restart import MAX_RESUMES, Resume
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.storage import write_json

WAIT = 10  # seconds; only reached when a test is about to fail


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


class Recorder:
    """Records the order of the jobs and how many ran at once."""

    def __init__(self):
        self.lock = threading.Lock()
        self.events = []
        self.running = 0
        self.peak = 0


def record(recorder, name, gate, context):
    with recorder.lock:
        recorder.running += 1
        recorder.peak = max(recorder.peak, recorder.running)
        recorder.events.append(("start", name))
    if gate is not None:
        assert gate.wait(WAIT)
    with recorder.lock:
        recorder.running -= 1
        recorder.events.append(("end", name))
    return {"name": name}


def hold(started, gate, context):
    """A job that says it started and then waits for the gate; it ignores cancel requests."""
    started.set()
    assert gate.wait(WAIT)
    return {"held": True}


def spin(started, context):
    """A job that works until it is asked to stop, like an import between two files."""
    done = 0
    while not context.cancelled() or not done:
        done += 1
        context.progress(done, 1_000_000)
        started.set()
        threading.Event().wait(0.001)
    return {"stopped_at": done}


def fail_with(error, context):
    raise error


def with_progress(steps, started, gate, context):
    context.progress(*steps)
    started.set()
    assert gate.wait(WAIT)
    return {}


def with_phases(started, gate, steps, context):
    for step in steps:
        context.progress(*step)
    started.set()
    assert gate.wait(WAIT)
    return {}


def quick(context):
    return {}


def with_bytes(started, gate, context):
    context.progress(5, 100, "bytes")
    started.set()
    assert gate.wait(WAIT)
    return {}


def queue_file(workspace):
    return json.loads((workspace.root / "queue.json").read_text(encoding="utf-8"))


def test_jobs_run_in_submission_order_one_at_a_time(queue):
    recorder, gate = Recorder(), threading.Event()
    first = queue.submit("demo", partial(record, recorder, "a", gate))
    second = queue.submit("demo", partial(record, recorder, "b", None))
    third = queue.submit("demo", partial(record, recorder, "c", None))
    assert (first.id, second.id, third.id) == ("j0001", "j0002", "j0003")
    assert first.state == "queued"
    assert queue.get(second.id).state == "queued"  # waits behind the first
    gate.set()
    for job in (first, second, third):
        assert queue.wait(job.id, WAIT).state == "done"
    assert recorder.events == [
        ("start", "a"),
        ("end", "a"),
        ("start", "b"),
        ("end", "b"),
        ("start", "c"),
        ("end", "c"),
    ]
    assert recorder.peak == 1
    assert queue.get(first.id).result == {"name": "a"}


def test_progress_says_what_its_units_count(queue):
    started, gate = threading.Event(), threading.Event()
    job = queue.submit("demo", partial(with_bytes, started, gate), "p0001", {})
    assert job.unit == "items"
    assert started.wait(WAIT)
    running = queue.get(job.id)
    assert (running.done, running.total, running.unit) == (5, 100, "bytes")
    gate.set()
    assert queue.wait(job.id, WAIT).unit == "bytes"


def test_job_record_has_the_timestamps_and_progress(queue):
    started, gate = threading.Event(), threading.Event()
    job = queue.submit("demo", partial(with_progress, (3, 10), started, gate), "p0001", {"path": "x"})
    assert (
        job.kind == "demo" and job.lane == "light" and job.project == "p0001" and job.params == {"path": "x"}
    )
    assert job.created and job.started is None and job.finished is None
    assert started.wait(WAIT)
    running = queue.get(job.id)
    assert (running.state, running.done, running.total, running.started) == (
        "running",
        3,
        10,
        running.started,
    )
    assert running.started is not None and running.finished is None
    gate.set()
    done = queue.wait(job.id, WAIT)
    assert done.state == "done" and done.finished and done.eta_seconds is None


def test_list_is_newest_first_and_can_filter_by_project(queue):
    one = queue.submit("demo", quick, "p0001")
    two = queue.submit("demo", quick, "p0002")
    three = queue.submit("demo", quick, "p0001")
    queue.wait(three.id, WAIT)
    assert [job.id for job in queue.list()] == [three.id, two.id, one.id]
    assert [job.id for job in queue.list("p0001")] == [three.id, one.id]
    assert queue.list("p0009") == []


def test_find_active_gives_the_newest_waiting_or_running_job_with_the_same_params(queue):
    started, gate = threading.Event(), threading.Event()
    first = queue.submit("demo", partial(hold, started, gate), "p0001", {"head": "knn", "views": 1})
    assert started.wait(WAIT)
    second = queue.submit("demo", quick, "p0001", {"head": "knn", "views": 1})
    assert queue.find_active("demo", "p0001", {"head": "knn"}).id == second.id
    assert queue.find_active("demo", "p0001", {"head": "ridge"}) is None
    assert queue.find_active("demo", "p0002", {"head": "knn"}) is None
    assert queue.find_active("other", "p0001", {}) is None
    gate.set()
    queue.wait(second.id, WAIT)
    assert queue.get(first.id).state == "done"
    assert queue.find_active("demo", "p0001", {"head": "knn"}) is None  # ended jobs are not twins


def test_submit_exclusive_waits_for_no_device_lane_and_gives_back_the_same_work_already_queued(queue):
    exclusive = partial(queue.submit_exclusive, "install", quick, {"family": "f1"}, "cpu")
    started, gate = threading.Event(), threading.Event()
    busy = queue.submit("embed", partial(hold, started, gate), lane="cpu")
    assert started.wait(WAIT)
    with pytest.raises(MlEnvBusy):
        exclusive()  # a job waits or runs in a device lane: the environment is not free
    gate.set()
    queue.wait(busy.id, WAIT)
    light_started, light_gate = threading.Event(), threading.Event()
    light = queue.submit("demo", partial(hold, light_started, light_gate))  # the light lane is not a device
    assert light_started.wait(WAIT)
    first = exclusive()
    assert first.lane == "cpu" and first.params == {"family": "f1"}
    light_gate.set()
    queue.wait(light.id, WAIT)
    queue.wait(first.id, WAIT)
    assert queue.get(first.id).state == "done"


def test_submit_exclusive_gives_back_the_active_twin_even_while_a_device_lane_works(queue):
    started, gate = threading.Event(), threading.Event()
    first = queue.submit_exclusive("install", partial(hold, started, gate), {"family": "f1"}, "cpu")
    assert started.wait(WAIT)
    assert queue.submit_exclusive("install", quick, {"family": "f1"}, "cpu").id == first.id
    with pytest.raises(MlEnvBusy):
        queue.submit_exclusive("install", quick, {"family": "f2"}, "cpu")  # other work: the lane is busy
    gate.set()
    queue.wait(first.id, WAIT)


def test_submit_once_gives_back_the_active_twin_and_queues_the_work_once_from_two_calls(queue, at_once):
    started, gate = threading.Event(), threading.Event()
    queue.submit("hold", partial(hold, started, gate))  # keeps the twins queued while the calls look
    assert started.wait(WAIT)
    jobs = at_once(queue, partial(queue.submit_once, "demo", quick, "p0001", {"head": "knn"}))
    assert len(jobs) == 2 and jobs[0].id == jobs[1].id
    assert [job.kind for job in queue.list("p0001")] == ["demo"]
    other = queue.submit_once("demo", quick, "p0001", {"head": "knn", "views": 4}, same={"head": "knn"})
    assert other.id == jobs[0].id  # only the values of ``same`` tell two jobs apart
    refused = queue.submit_once("demo", quick, "p0001", {"head": "knn"}, covers=lambda job: False)
    assert refused.id != jobs[0].id  # a twin that does not cover the work is not taken
    gate.set()
    queue.wait(refused.id, WAIT)
    assert queue.submit_once("demo", quick, "p0001", {"head": "knn"}).id not in {jobs[0].id, refused.id}


def test_get_and_cancel_of_an_unknown_job(queue):
    with pytest.raises(JobNotFound) as error:
        queue.get("j9999")
    assert error.value.code == "job_not_found" and error.value.params == {"job": "j9999"}
    with pytest.raises(JobNotFound):
        queue.cancel("j9999")
    with pytest.raises(JobNotFound):
        queue.wait("j9999")


def test_a_view_is_a_copy(queue):
    job = queue.submit("demo", quick, params={"a": 1})
    queue.wait(job.id, WAIT)
    view = queue.get(job.id)
    view.params["a"] = 2
    view.state = "queued"
    assert queue.get(job.id).params == {"a": 1} and queue.get(job.id).state == "done"


def test_unknown_lane_is_a_programming_error(queue):
    with pytest.raises(ValueError):
        queue.submit("demo", quick, lane="gpu")


def test_cancel_a_queued_job_takes_effect_at_once_and_it_never_runs(queue):
    recorder, gate, started = Recorder(), threading.Event(), threading.Event()
    queue.submit("demo", partial(hold, started, gate))
    assert started.wait(WAIT)
    cleaned, heard = [], []
    queue.finished.add(heard.append)
    waiting = queue.submit(
        "demo", partial(record, recorder, "never", None), cleanup=partial(cleaned.append, "x")
    )
    cancelled = queue.cancel(waiting.id)
    assert cancelled.state == "cancelled" and cancelled.finished and cleaned == ["x"]
    assert [job.id for job in heard] == [waiting.id]
    gate.set()
    follower = queue.submit("demo", partial(record, recorder, "after", None))
    assert queue.wait(follower.id, WAIT).state == "done"
    assert recorder.events == [("start", "after"), ("end", "after")]
    assert queue.get(waiting.id).state == "cancelled"


def test_cancel_a_running_job_stops_it_at_its_next_check(queue):
    started = threading.Event()
    job = queue.submit("demo", partial(spin, started))
    assert started.wait(WAIT)
    asked = queue.cancel(job.id)
    assert asked.state in ("running", "cancelled")  # cooperative: it may not have noticed yet
    ended = queue.wait(job.id, WAIT)
    assert ended.state == "cancelled" and ended.finished
    assert ended.result is not None and ended.result["stopped_at"] > 0  # the partial result is kept
    assert ended.error_code is None
    with pytest.raises(JobFinished) as error:
        queue.cancel(job.id)
    assert error.value.code == "job_finished" and error.value.params == {"job": job.id, "state": "cancelled"}


def test_asking_twice_to_cancel_a_running_job_is_harmless(queue):
    started, gate = threading.Event(), threading.Event()
    job = queue.submit("demo", partial(hold, started, gate))
    assert started.wait(WAIT)
    assert not queue.get(job.id).cancel_requested
    asked = queue.cancel(job.id)
    assert asked.state == "running" and asked.cancel_requested and queue.get(job.id).cancel_requested
    assert queue.cancel(job.id).state == "running"
    gate.set()
    # the job never looked at the flag, so it was not stopped: it finished
    assert queue.wait(job.id, WAIT).state == "done"


def test_a_finished_job_cannot_be_cancelled(queue):
    job = queue.submit("demo", quick)
    queue.wait(job.id, WAIT)
    with pytest.raises(JobFinished) as error:
        queue.cancel(job.id)
    assert error.value.params["state"] == "done"


def test_an_app_error_becomes_a_failed_job_with_its_code_and_params(queue):
    job = queue.submit("demo", partial(fail_with, DiskFull("x")))
    ended = queue.wait(job.id, WAIT)
    assert ended.state == "failed" and ended.result is None and ended.finished
    assert ended.error_code == "disk_full" and ended.error_params == {}  # the path goes to the log
    after = queue.submit("demo", quick)
    assert queue.wait(after.id, WAIT).state == "done"


def test_an_unexpected_exception_becomes_unknown_and_is_logged(queue, caplog):
    with caplog.at_level(logging.ERROR, logger=scheduler_module.LOGGER.name):
        job = queue.submit("demo", partial(fail_with, RuntimeError("secret detail")))
        ended = queue.wait(job.id, WAIT)
    assert ended.state == "failed" and ended.error_code == "unknown"
    assert "secret detail" not in json.dumps(ended.error_params)
    assert "secret detail" in caplog.text  # the log has the traceback, the API never does


def test_cleanup_runs_after_a_job_ended(queue):
    cleaned = []
    job = queue.submit("demo", quick, cleanup=partial(cleaned.append, "x"))
    queue.wait(job.id, WAIT)
    assert cleaned == ["x"]


def test_wait_gives_the_running_job_when_the_timeout_passes(queue):
    started, gate = threading.Event(), threading.Event()
    job = queue.submit("demo", partial(hold, started, gate))
    assert queue.wait(job.id, 0.01).state in ("queued", "running")
    gate.set()
    assert queue.wait(job.id, WAIT).state == "done"


@pytest.mark.parametrize(
    ("elapsed", "done", "total", "expected"),
    [
        (4.0, 50, 100, None),  # not 5 s yet
        (6.0, 4, 100, None),  # not 5 % yet
        (10.0, 10, 100, 90),  # 1 s per unit, 90 units left
        (10.0, 100, 100, 0),
        (10.0, 5, 0, None),  # total unknown
        (10.0, 0, 100, None),  # nothing done: no rate
    ],
)
def test_eta_only_after_5_seconds_and_5_percent(workspace, elapsed, done, total, expected):
    clock = Clock()
    scheduler = Scheduler(workspace, clock)
    scheduler.start()
    started, gate = threading.Event(), threading.Event()
    try:
        job = scheduler.submit("demo", partial(with_progress, (done, total), started, gate))
        assert started.wait(WAIT)
        clock.now += elapsed
        assert scheduler.get(job.id).eta_seconds == expected
        assert scheduler.list()[0].eta_seconds == expected
    finally:
        gate.set()
        scheduler.shutdown()


def test_queue_file_is_written_on_every_change(queue, workspace):
    assert not (workspace.root / "queue.json").exists()
    started, gate = threading.Event(), threading.Event()
    job = queue.submit("demo", partial(hold, started, gate), "p0001", {"files": 2})
    assert started.wait(WAIT)
    data = queue_file(workspace)
    assert data["format_version"] == 1
    assert [(item["id"], item["state"]) for item in data["jobs"]] == [(job.id, "running")]
    assert data["jobs"][0]["params"] == {"files": 2} and "eta_seconds" not in data["jobs"][0]
    gate.set()
    queue.wait(job.id, WAIT)
    final = queue_file(workspace)["jobs"][0]
    assert final["state"] == "done" and final["finished"] and final["result"] == {"held": True}


def test_progress_is_written_at_most_once_per_interval(workspace):
    clock = Clock()
    scheduler = Scheduler(workspace, clock)
    scheduler.start()
    started, gate = threading.Event(), threading.Event()
    try:
        job = scheduler.submit("demo", partial(with_progress, (1, 10), started, gate))
        assert started.wait(WAIT)
        context = scheduler_module.JobContext(scheduler, scheduler._entries[job.id])
        context.progress(5, 10)  # same instant as the write of "running": not written
        stored = queue_file(workspace)["jobs"][0]["progress"]
        assert stored == {"done": 0, "total": 0, "unit": "items", "phase": None, "kept": 0}
        clock.now += scheduler_module.PERSIST_INTERVAL + 0.1
        context.progress(7, 10)
        stored = queue_file(workspace)["jobs"][0]["progress"]
        assert stored == {"done": 7, "total": 10, "unit": "items", "phase": None, "kept": 0}
        assert scheduler.get(job.id).done == 7  # readers always see the latest
        context.progress(2, 10, kept=5)  # a worker that names its kept images before it passes them
        assert (scheduler.get(job.id).done, scheduler.get(job.id).kept) == (2, 2)
    finally:
        gate.set()
        scheduler.shutdown()


def test_restart_reads_queue_json_writes_the_interrupted_jobs_back_and_runs_none_again(workspace):
    jobs = [stored_job(1, "done", result={"counts": {"added": 1}}), stored_job(2, "queued")]
    write_json(workspace.root / "queue.json", {"format_version": 1, "jobs": jobs})
    scheduler = Scheduler(workspace)
    assert scheduler.get("j0001").result == {"counts": {"added": 1}}
    assert queue_file(workspace)["jobs"][1]["error_code"] == "interrupted"  # written back at once
    scheduler.start()
    follower = scheduler.submit("demo", quick)
    try:
        assert scheduler.wait(follower.id, WAIT).state == "done"
        assert scheduler.get("j0002").state == "failed"
    finally:
        scheduler.shutdown()


def test_restart_after_a_real_run_never_reruns_a_queued_job(workspace):
    ran = []
    first = Scheduler(workspace)  # never started: its jobs stay queued, as after a crash
    waiting = first.submit("demo", partial(ran.append, "x"))
    second = Scheduler(workspace)
    assert second.get(waiting.id).state == "failed" and second.get(waiting.id).error_code == "interrupted"
    second.start()
    follower = second.submit("demo", quick)
    try:
        second.wait(follower.id, WAIT)
        assert ran == [] and follower.id == "j0002"  # ids never repeat across restarts
    finally:
        second.shutdown()


def test_the_history_keeps_only_the_last_finished_jobs(workspace, monkeypatch):
    monkeypatch.setattr(queue_file_module, "RETAIN", 3)
    scheduler = Scheduler(workspace)
    scheduler.start()
    started, gate = threading.Event(), threading.Event()
    try:
        blocker = scheduler.submit("demo", partial(hold, started, gate))
        assert started.wait(WAIT)
        waiting = [scheduler.submit("demo", quick) for _ in range(5)]
        gate.set()
        scheduler.wait(waiting[-1].id, WAIT)
        ids = [item.id for item in scheduler.list()]
        assert ids == [item.id for item in reversed(waiting[-3:])]  # the blocker and two more were forgotten
        assert blocker.id not in ids
        assert [item["id"] for item in queue_file(workspace)["jobs"]] == ids[::-1]
        with pytest.raises(JobNotFound):
            scheduler.get(blocker.id)
    finally:
        gate.set()
        scheduler.shutdown()


def test_shutdown_asks_the_running_job_to_stop_and_waits_for_it(workspace):
    scheduler = Scheduler(workspace)
    scheduler.start()
    started = threading.Event()
    running = scheduler.submit("demo", partial(spin, started))
    assert started.wait(WAIT)
    waiting = scheduler.submit("demo", quick)
    scheduler.shutdown()
    stopped = scheduler.get(running.id)  # the app closing is no cancel by a person: it reads as after a crash
    assert (stopped.state, stopped.error_code, stopped.cancel_requested) == ("failed", "interrupted", False)
    assert scheduler.get(waiting.id).state == "queued"  # it never ran
    states = {item["id"]: item["state"] for item in queue_file(workspace)["jobs"]}
    assert states == {running.id: "failed", waiting.id: "queued"}
    restarted = Scheduler(workspace)
    assert restarted.get(waiting.id).error_code == "interrupted"


def test_shutdown_gives_up_on_a_job_that_does_not_stop(workspace):
    scheduler = Scheduler(workspace)
    scheduler.start()
    started, gate = threading.Event(), threading.Event()
    job = scheduler.submit("demo", partial(hold, started, gate))
    assert started.wait(WAIT)
    scheduler.shutdown(timeout=0.05)
    assert scheduler.get(job.id).state == "running"
    assert Scheduler(workspace).get(job.id).error_code == "interrupted"  # what the next start will see
    gate.set()
    scheduler.shutdown()  # now it ends


def test_shutdown_waits_for_all_the_lanes_within_one_deadline(workspace):
    scheduler = Scheduler(workspace)
    scheduler.start()
    gate = threading.Event()
    starts = [threading.Event() for _ in range(3)]
    jobs = [
        scheduler.submit("demo", partial(hold, starts[0], gate)),
        scheduler.submit("embed", partial(hold, starts[1], gate), lane="cpu"),
        scheduler.submit("embed", partial(hold, starts[2], gate), lane="cuda:0"),
    ]
    try:
        assert all(started.wait(WAIT) for started in starts)
        waits = []
        for thread in scheduler._threads.values():
            thread.join = lambda wait, thread=thread, join=thread.join: waits.append(wait) or join(wait)
        scheduler.shutdown(timeout=1.0)
        # every lane is waited for up to the one deadline, so each wait is what is left of it
        assert len(waits) >= 3 and waits == sorted(waits, reverse=True)
        assert waits[0] <= 1.0 and waits[-1] < waits[0]
        assert {scheduler.get(job.id).state for job in jobs} == {"running"}
    finally:
        gate.set()
        scheduler.shutdown()


def test_a_stop_request_interrupts_the_running_job_before_anyone_waits(workspace):
    scheduler = Scheduler(workspace)
    scheduler.start()
    started = threading.Event()
    job = scheduler.submit("demo", partial(spin, started))
    assert started.wait(WAIT)
    scheduler.request_stop()
    assert scheduler.wait(job.id, WAIT).error_code == "interrupted"
    scheduler.shutdown(deadline=time.monotonic())


def test_start_twice_does_not_add_workers(queue):
    queue.start()
    assert len(queue._threads) == len(scheduler_module.LANES)


def test_a_device_lane_runs_beside_the_light_lane_and_records_its_device(queue):
    recorder, gate = Recorder(), threading.Event()
    light = queue.submit("demo", partial(record, recorder, "light", gate))
    heavy = queue.submit("embed", partial(record, recorder, "cpu", gate), lane="cpu")
    deadline = threading.Event()
    while recorder.peak < 2 and not deadline.wait(0.01):
        pass
    assert recorder.peak == 2  # both run at once
    gate.set()
    assert queue.wait(light.id, WAIT).device is None
    done = queue.wait(heavy.id, WAIT)
    assert (done.lane, done.device, done.state) == ("cpu", "cpu", "done")
    assert queue.lanes() == ["light", "scan", "cpu"]


def test_only_a_running_job_of_a_device_lane_makes_the_device_busy(queue):
    started, gate = threading.Event(), threading.Event()
    queue.submit("scan", partial(hold, started, gate), lane="scan")
    assert started.wait(WAIT) and not queue.device_busy()  # a scan or a light job is not heavy
    started_heavy = threading.Event()
    heavy = queue.submit("embed", partial(hold, started_heavy, gate), lane="cpu")
    assert started_heavy.wait(WAIT) and queue.device_busy()
    gate.set()
    queue.wait(heavy.id, WAIT)
    assert not queue.device_busy()


def test_a_light_job_does_not_wait_for_a_scan_and_neither_has_a_device(queue):
    recorder, gate = Recorder(), threading.Event()
    scan = queue.submit("demo", partial(record, recorder, "scan", gate), lane="scan")
    light = queue.submit("demo", partial(record, recorder, "light", gate))
    deadline = threading.Event()
    while recorder.peak < 2 and not deadline.wait(0.01):
        pass
    assert recorder.peak == 2  # the import runs while the scan holds its own lane
    gate.set()
    assert [queue.wait(job.id, WAIT).device for job in (scan, light)] == [None, None]


def test_one_heavy_job_per_device_and_devices_in_parallel(queue):
    recorder, gate = Recorder(), threading.Event()
    first = queue.submit("embed", partial(record, recorder, "gpu-a", gate), lane="cuda:0")
    second = queue.submit("embed", partial(record, recorder, "gpu-b", None), lane="cuda:0")
    other = queue.submit("embed", partial(record, recorder, "cpu", gate), lane="cpu")
    while recorder.peak < 2:
        threading.Event().wait(0.01)
    assert queue.get(second.id).state == "queued"  # waits behind the first on the same GPU
    gate.set()
    for job in (first, second, other):
        assert queue.wait(job.id, WAIT).state == "done"
    assert recorder.peak == 2
    assert queue_file(queue.workspace)["jobs"][0]["device"] == "cuda:0"


def test_cancel_works_on_a_device_lane(queue):
    started = threading.Event()
    job = queue.submit("embed", partial(spin, started), lane="mps")
    assert started.wait(WAIT)
    queue.cancel(job.id)
    assert queue.wait(job.id, WAIT).state == "cancelled"


def test_unknown_lanes_are_refused(queue):
    for lane in ("gpu", "cuda", "cuda:x", "net"):
        with pytest.raises(ValueError):
            queue.submit("demo", quick, lane=lane)


def test_a_job_queued_on_a_device_before_start_gets_its_lane_at_start(workspace):
    scheduler = Scheduler(workspace)
    job = scheduler.submit("embed", quick, lane="cpu")
    scheduler.start()
    try:
        assert scheduler.wait(job.id, WAIT).state == "done"
    finally:
        scheduler.shutdown()


def test_busy_reasons_name_the_queued_and_running_jobs_of_one_project(queue):
    gate, started = threading.Event(), threading.Event()
    queue.submit("demo", partial(hold, started, gate), "p0001")
    assert started.wait(WAIT)
    waiting = queue.submit("demo", quick, "p0001")
    queue.submit("demo", quick, "p0002")
    assert queue.busy_reasons("p0001") == ["demo"]  # the kind, once: no job id reaches a text
    gate.set()
    queue.wait(waiting.id, WAIT)
    assert queue.busy_reasons("p0001") == []


def test_a_step_of_a_bigger_action_is_busy_as_that_action(queue):
    gate, started = threading.Event(), threading.Event()
    step = queue.submit("reading", partial(hold, started, gate), "p0001", {"step_of": "learning"})
    assert started.wait(WAIT)
    assert queue.busy_reasons("p0001") == ["learning"]
    gate.set()
    queue.wait(step.id, WAIT)


def test_a_job_keeps_the_phase_it_reports_and_writes_it_to_queue_json(workspace):
    scheduler = Scheduler(workspace)
    scheduler.start()
    started, gate = threading.Event(), threading.Event()
    try:
        job = scheduler.submit("demo", partial(with_phases, started, gate, [(1, 4, "items", "predict")]))
        assert started.wait(WAIT)
        assert scheduler.get(job.id).phase == "predict"
        assert scheduler.list()[0].phase == "predict"
        gate.set()
        assert scheduler.wait(job.id, WAIT).phase is None  # it ended well: no step any more
    finally:
        gate.set()
        scheduler.shutdown()
    assert queue_file(workspace)["jobs"][0]["progress"] == {
        "done": 1,
        "total": 4,
        "unit": "items",
        "phase": None,
        "kept": 0,
    }


def test_the_params_a_running_job_adds_are_in_its_view_and_do_not_change_what_it_matches(workspace):
    scheduler = Scheduler(workspace, Clock())
    scheduler.start()
    started, gate = threading.Event(), threading.Event()
    try:
        job = scheduler.submit(
            "demo", partial(with_phases, started, gate, [(0, 1, "items", "x")]), params={"a": 1}
        )
        assert started.wait(WAIT)
        scheduler.report_params(scheduler._entries[job.id], {"kept_epochs": 3})
        assert scheduler.get(job.id).params == {"a": 1, "kept_epochs": 3}
        assert scheduler.find_active("demo", None, {"a": 1}) is not None
    finally:
        gate.set()
        scheduler.shutdown()


def test_a_job_that_ends_in_steps_of_unknown_size_keeps_the_progress_of_its_last_sized_step(workspace):
    scheduler = Scheduler(workspace)
    scheduler.start()
    started, gate = threading.Event(), threading.Event()
    steps = [
        (2, 3, "items", "train"),
        (3, 3, "items", "train"),
        (0, 0, "items", "measure"),
        (0, 0, "items", "write"),
    ]
    try:
        job = scheduler.submit("demo", partial(with_phases, started, gate, steps))
        assert started.wait(WAIT)
        gate.set()
        done = scheduler.wait(job.id, WAIT)
    finally:
        gate.set()
        scheduler.shutdown()
    assert (done.state, done.done, done.total, done.phase) == ("done", 3, 3, None)


def test_a_job_that_names_no_phase_has_none_and_the_two_argument_call_still_works(queue):
    started, gate = threading.Event(), threading.Event()
    job = queue.submit("demo", partial(with_progress, (3, 10), started, gate))
    assert started.wait(WAIT)
    assert queue.get(job.id).phase is None
    gate.set()


def test_the_progress_a_job_reports_reaches_the_eta_of_the_job(workspace):
    # the arithmetic of the phases is tested in test_job_entry.py; here only that the scheduler passes it on
    clock = Clock()
    scheduler = Scheduler(workspace, clock)
    scheduler.start()
    started, gate = threading.Event(), threading.Event()
    try:
        job = scheduler.submit("demo", partial(with_phases, started, gate, [(0, 100, "items", "patches")]))
        assert started.wait(WAIT)
        entry = scheduler._entries[job.id]
        scheduler.report_progress(entry, 0, 100, "items", "predict")
        clock.now += 10.0
        scheduler.report_progress(entry, 10, 100, "items", "predict")
        assert scheduler.get(job.id).eta_seconds == 90
    finally:
        gate.set()
        scheduler.shutdown()


def test_a_job_that_ends_well_is_in_no_phase_and_a_failed_one_keeps_its_phase(queue):
    def write_then(fail, context):
        context.progress(0, 0, "items", "write")
        if fail:
            raise RuntimeError("disk")
        return {}

    done = queue.wait(queue.submit("demo", partial(write_then, False)).id, WAIT)
    failed = queue.wait(queue.submit("demo", partial(write_then, True)).id, WAIT)
    assert done.state == "done" and done.phase is None
    assert failed.state == "failed" and failed.phase == "write"


def stored_job(number, state, **extra):
    """A job as ``queue.json`` holds it."""
    return {
        "id": f"j{number:04d}",
        "kind": "demo",
        "lane": "light",
        "project": "p0001",
        "state": state,
        "created": "2026-01-01T00:00:00+00:00",
        "params": {},
        "progress": {"done": 4, "total": 10},
        "started": "2026-01-01T00:00:01+00:00" if state == "running" else None,
        "finished": None,
        "result": None,
        "error_code": None,
        "error_params": {},
        **extra,
    }


def answer(value, context):
    context.progress(10, 10)
    return {"value": value}


def queue_again(holder, calls, value, kind="demo"):
    """The function that queues a ``demo`` job: what a remake calls with the arguments of the job."""
    calls.append(value)
    return holder["scheduler"].submit(kind, partial(answer, value), "p0001", {}, resume=Resume("demo", {}))


def refuse(value):
    raise DiskFull("somewhere")


def restarted(workspace, *jobs, remake=None):
    write_json(workspace.root / "queue.json", {"format_version": 1, "jobs": list(jobs)})
    scheduler = Scheduler(workspace)
    if remake is not None:
        scheduler.remakes.add("demo", remake)
    return scheduler


def test_a_running_job_that_can_be_made_again_goes_back_to_the_queue_and_keeps_its_id(workspace):
    holder, calls = {}, []
    resume = {"name": "demo", "args": {"value": 3}}
    scheduler = restarted(
        workspace, stored_job(1, "running", resume=resume), remake=partial(queue_again, holder, calls)
    )
    holder["scheduler"] = scheduler
    job = scheduler.get("j0001")
    assert (job.state, job.resumed, job.started, job.done) == ("queued", 1, None, 0)  # no stale progress
    stored = queue_file(workspace)["jobs"][0]
    assert (stored["state"], stored["resumed"], stored["resume"]) == ("queued", 1, resume)
    scheduler.start()
    try:
        done = scheduler.wait("j0001", WAIT)
        assert (done.state, done.result, done.resumed) == ("done", {"value": 3}, 1)
        assert calls == [3] and [item.id for item in scheduler.list()] == ["j0001"]  # no other job
        assert queue_file(workspace)["jobs"][0]["resume"] is None  # kept only while it waits or runs
    finally:
        scheduler.shutdown()


def test_a_scheduler_started_for_a_command_starts_only_the_jobs_the_command_queues(workspace):
    holder, calls = {}, []
    resume = {"name": "demo", "args": {"value": 3}}
    ended = {"resumable": True, "finished": "2026-01-01T00:00:02+00:00", "params": {"other": 1}}
    paused = stored_job(8, "cancelled", resume=resume, **ended)
    stored = stored_job(9, "queued", resume=resume)
    scheduler = restarted(workspace, paused, stored, remake=partial(queue_again, holder, calls))
    holder["scheduler"] = scheduler
    scheduler.start(only_mine=True)
    try:
        own = scheduler.submit("demo", quick)
        assert scheduler.wait(own.id, WAIT).state == "done"
        assert (scheduler.get("j0009").state, calls) == ("queued", [])  # not started, and not remade
        scheduler.resume("j0008")  # a job the command resumes is its own
        assert scheduler.wait("j0008", WAIT).state == "done" and calls == [3]
        assert queue_file(workspace)["jobs"][1]["resumed"] == 0
    finally:
        scheduler.shutdown()


def test_the_jobs_of_a_project_include_the_import_that_made_it(workspace):
    made = stored_job(
        7, "done", project=None, result={"project": "p0007"}, finished="2026-01-01T00:00:02+00:00"
    )
    other = stored_job(8, "done", finished="2026-01-01T00:00:03+00:00")
    scheduler = restarted(workspace, made, other)
    assert [job.id for job in scheduler.list("p0007")] == ["j0007"]
    assert [job.id for job in scheduler.list("p0001")] == ["j0008"]


def test_clearing_the_jobs_of_a_project_takes_the_same_ones_the_list_shows(workspace):
    made = stored_job(
        7, "done", project=None, result={"project": "p0007"}, finished="2026-01-01T00:00:02+00:00"
    )
    other = stored_job(8, "done", finished="2026-01-01T00:00:03+00:00")
    scheduler = restarted(workspace, made, other)
    assert scheduler.forget_finished("p0007") == ("j0007",)
    assert [job.id for job in scheduler.list()] == ["j0008"]


def test_a_job_whose_result_is_not_a_mapping_still_lists_under_its_project(workspace):
    plain = stored_job(9, "done", result=True, finished="2026-01-01T00:00:04+00:00")
    scheduler = restarted(workspace, plain)
    assert [job.id for job in scheduler.list("p0001")] == ["j0009"]


def test_a_job_found_running_after_its_resume_ends_interrupted_so_a_crash_never_loops(workspace):
    stored = stored_job(1, "running", resumed=1, crashes=1, resume={"name": "demo", "args": {}})
    job = restarted(workspace, stored).get("j0001")
    assert (job.state, job.error_code, job.resumed) == ("failed", "interrupted", 1)
    assert MAX_RESUMES == 1


def test_a_queued_job_that_can_be_made_again_keeps_waiting_without_counting_a_resume(workspace):
    stored = stored_job(1, "queued", resumed=1, resume={"name": "demo", "args": {}})
    job = restarted(workspace, stored).get("j0001")
    assert (job.state, job.resumed) == ("queued", 1)


def test_a_job_that_cannot_be_made_again_ends_interrupted_when_the_queue_was_last_written(workspace):
    jobs = [stored_job(1, "running"), stored_job(2, "queued")]
    write_json(workspace.root / "queue.json", {"format_version": 1, "jobs": jobs})
    os.utime(workspace.root / "queue.json", (1_767_240_000, 1_767_240_000))  # 2026-01-01T04:00:00Z
    scheduler = Scheduler(workspace)  # the restart comes much later: it is never the end of a job
    first, second = scheduler.get("j0001"), scheduler.get("j0002")
    assert (first.state, first.error_code, first.finished) == (
        "failed",
        "interrupted",
        "2026-01-01T04:00:00+00:00",
    )
    assert second.error_code == "interrupted" and second.finished == first.finished


def test_the_progress_of_a_running_job_rewrites_the_queue_so_its_time_is_the_last_write(workspace):
    clock = Clock()
    scheduler = Scheduler(workspace, clock=clock)
    scheduler.start()
    started, gate = threading.Event(), threading.Event()
    try:
        job = scheduler.submit("demo", partial(with_progress, (3, 9), started, gate))
        assert started.wait(WAIT)
        os.utime(workspace.root / "queue.json", (1_767_240_000, 1_767_240_000))
        clock.now += scheduler_module.PERSIST_INTERVAL
        scheduler.report_progress(scheduler._entries[job.id], 4, 9)
        assert (workspace.root / "queue.json").stat().st_mtime > 1_767_240_000
        assert queue_file(workspace)["jobs"][0]["progress"]["done"] == 4
    finally:
        gate.set()
        scheduler.shutdown()


def test_a_remake_that_raises_ends_the_job_with_its_code(workspace):
    scheduler = restarted(
        workspace, stored_job(1, "running", resume={"name": "demo", "args": {"value": 1}}), remake=refuse
    )
    scheduler.start()
    try:
        job = scheduler.wait("j0001", WAIT)
        assert (job.state, job.error_code, job.finished is not None) == ("failed", "disk_full", True)
    finally:
        scheduler.shutdown()


def test_a_job_whose_remake_is_unknown_ends_interrupted(workspace):
    scheduler = restarted(workspace, stored_job(1, "running", resume={"name": "gone", "args": {}}))
    scheduler.start()
    try:
        assert scheduler.wait("j0001", WAIT).error_code == "interrupted"
    finally:
        scheduler.shutdown()


def test_a_remake_that_queues_another_kind_adds_that_job_and_the_old_one_ends_interrupted(workspace):
    holder, calls = {}, []
    scheduler = restarted(
        workspace,
        stored_job(9, "running", resume={"name": "demo", "args": {"value": 2, "kind": "other"}}),
        remake=partial(queue_again, holder, calls),
    )
    holder["scheduler"] = scheduler
    scheduler.start()
    try:
        assert scheduler.wait("j0009", WAIT).error_code == "interrupted"
        other = next(job for job in scheduler.list() if job.id != "j0009")
        assert (other.kind, scheduler.wait(other.id, WAIT).result) == ("other", {"value": 2})
    finally:
        scheduler.shutdown()


def remember_resume(started, seen, context):
    """A job that works until it is asked to stop, and remembers whether it would go on later."""
    context.progress(3, 10, phase="train")
    started.set()
    while not context.cancelled():
        threading.Event().wait(0.001)
    seen.append(context.resumes_later())
    return {"cancelled": True}


def test_a_clean_shutdown_sends_a_running_job_that_can_be_made_again_back_to_the_queue(workspace):
    scheduler = Scheduler(workspace)
    scheduler.start()
    started, seen = threading.Event(), []
    resume = Resume("demo", {"value": 5})
    job = scheduler.submit("demo", partial(remember_resume, started, seen), "p0001", resume=resume)
    plain = scheduler.submit("demo", quick, "p0001")  # queued behind, cannot be made again
    assert started.wait(WAIT)
    scheduler.shutdown()
    assert seen == [True]  # it knew to keep its files
    back = scheduler.get(job.id)
    assert (back.state, back.started, back.done, back.total, back.phase) == ("queued", None, 0, 0, None)
    assert (back.resumed, back.crashes) == (1, 0)  # the screens say it started again; no crash used up
    assert back.earlier_seconds >= 0
    stored = {item["id"]: item for item in queue_file(workspace)["jobs"]}
    assert stored[job.id]["resume"] == {"name": "demo", "args": {"value": 5}}
    again = Scheduler(workspace)
    assert (again.get(job.id).state, again.get(job.id).resumed) == ("queued", 1)  # kept across the restart
    assert again.get(plain.id).error_code == "interrupted"


def test_a_cancel_asked_by_a_person_stays_a_cancel_when_the_app_closes(workspace):
    scheduler = Scheduler(workspace)
    scheduler.start()
    started, seen = threading.Event(), []
    job = scheduler.submit("demo", partial(remember_resume, started, seen), resume=Resume("demo", {}))
    assert started.wait(WAIT)
    scheduler.cancel(job.id)
    scheduler.shutdown()
    assert seen == [False] and scheduler.get(job.id).state == "cancelled"


def test_a_cancelled_job_that_can_be_made_again_resumes_with_its_id_when_a_person_asks(workspace):
    holder, calls, started, seen = {}, [], threading.Event(), []
    scheduler = Scheduler(workspace)
    holder["scheduler"] = scheduler
    scheduler.remakes.add("demo", partial(queue_again, holder, calls))
    scheduler.start()
    try:
        resume = Resume("demo", {"value": 4})
        job = scheduler.submit("demo", partial(remember_resume, started, seen), "p0001", resume=resume)
        assert started.wait(WAIT)
        scheduler.cancel(job.id)
        cancelled = scheduler.wait(job.id, WAIT)
        assert (cancelled.state, cancelled.resumable) == ("cancelled", True)
        assert queue_file(workspace)["jobs"][0]["resume"] == resume.to_json()  # kept for the person
        twin = scheduler.submit("demo", partial(hold, threading.Event(), threading.Event()), "p0001")
        with pytest.raises(JobTwinActive):  # the same work already waits or runs
            scheduler.resume(job.id)
        scheduler.cancel(twin.id)
        scheduler.wait(twin.id, WAIT)
        assert scheduler.resume(job.id).state == "queued"
        done = scheduler.wait(job.id, WAIT)
        assert (done.state, done.result, done.resumed, done.resumable) == ("done", {"value": 4}, 1, False)
        assert calls == [4] and seen == [False]
        with pytest.raises(JobNotResumable):  # it ended well: nothing to go on from
            scheduler.resume(job.id)
    finally:
        scheduler.shutdown()


def test_a_job_that_cannot_be_made_again_or_still_runs_is_not_resumed(queue):
    started, gate = threading.Event(), threading.Event()
    with queue.hold():
        cancelled = queue.cancel(queue.submit("demo", quick).id)
    running = queue.submit("demo", partial(hold, started, gate))
    assert started.wait(WAIT)
    assert not cancelled.resumable
    with pytest.raises(JobNotResumable):
        queue.resume(cancelled.id)
    with pytest.raises(JobActive):
        queue.resume(running.id)
    gate.set()


def test_an_interrupted_job_that_can_be_made_again_stays_resumable(workspace):
    resume = {"name": "demo", "args": {}}
    stored = stored_job(1, "running", resumed=1, crashes=1, resume=resume)
    job = restarted(workspace, stored).get("j0001")  # no second restart by itself, but a person may resume it
    assert (job.state, job.error_code, job.resumable) == ("failed", "interrupted", True)
    assert queue_file(workspace)["jobs"][0]["resume"] == resume


def test_clearing_the_finished_jobs_keeps_the_ones_a_person_can_resume(workspace):
    resume, finished = {"name": "demo", "args": {}}, "2026-01-01T00:00:02+00:00"
    paused = stored_job(1, "cancelled", finished=finished, resumable=True, resume=resume)
    interrupted = stored_job(2, "running", resumed=1, crashes=1, resume=resume)
    scheduler = restarted(workspace, paused, interrupted, stored_job(3, "done", finished=finished))
    gone = []
    scheduler.forgotten.add(lambda job: gone.append(job.id))
    assert [scheduler.get(job).resumable for job in ("j0001", "j0002")] == [True, True]
    assert scheduler.forget_finished() == ("j0003",) and gone == ["j0003"]
    assert [item["id"] for item in queue_file(workspace)["jobs"]] == ["j0001", "j0002"]


def test_a_job_being_made_again_is_never_its_own_twin(workspace):
    holder, found = {}, []

    def twin_then_queue(value):
        found.append(holder["scheduler"].find_active("demo", "p0001", {}))
        return holder["scheduler"].submit("demo", partial(answer, value), "p0001")

    scheduler = restarted(
        workspace,
        stored_job(1, "running", resume={"name": "demo", "args": {"value": 1}}),
        remake=twin_then_queue,
    )
    holder["scheduler"] = scheduler
    scheduler.start()
    try:
        assert scheduler.wait("j0001", WAIT).state == "done" and found == [None]
    finally:
        scheduler.shutdown()


def test_a_finish_listener_hears_every_job_after_it_ended(queue):
    heard = []
    queue.finished.add(lambda job: heard.append((job.kind, job.state, queue.get(job.id).state)))
    ok = queue.submit("demo", partial(record, Recorder(), "a", None))
    failing = queue.submit("demo", lambda context: 1 / 0)
    queue.wait(ok.id, WAIT)
    queue.wait(failing.id, WAIT)
    deadline = threading.Event()
    while len(heard) < 2 and not deadline.wait(0.02):
        pass
    assert sorted(heard) == [("demo", "done", "done"), ("demo", "failed", "failed")]


def test_a_forgotten_job_leaves_queue_json_and_an_active_one_cannot_be_forgotten(workspace, queue):
    gone = []
    queue.forgotten.add(lambda job: gone.append(job.id))
    done = queue.submit("demo", lambda context: {}, "p0001")
    queue.wait(done.id, WAIT)
    started, gate = threading.Event(), threading.Event()
    running = queue.submit("demo", partial(hold, started, gate), "p0002")
    assert started.wait(WAIT)
    assert queue.forget(done.id).id == done.id
    assert [item["id"] for item in queue_file(workspace)["jobs"]] == [running.id]
    with pytest.raises(JobActive):
        queue.forget(running.id)
    with pytest.raises(JobNotFound):
        queue.forget(done.id)
    assert queue.forget_finished() == ()
    gate.set()
    queue.wait(running.id, WAIT)
    assert queue.forget_finished("p0001") == ()
    assert queue.forget_finished() == (running.id,)
    assert queue_file(workspace)["jobs"] == [] and gone == [done.id, running.id]


def test_a_job_a_person_waits_for_runs_before_the_queued_batch_jobs(queue):
    recorder, gate, started = Recorder(), threading.Event(), threading.Event()
    running = queue.submit("demo", partial(hold, started, gate))
    assert started.wait(WAIT)
    batch = queue.submit("demo", partial(record, recorder, "batch", None))
    later = queue.submit("demo", partial(record, recorder, "later", None))
    urgent = queue.submit("demo", partial(record, recorder, "urgent", None), first=True)
    assert [queue.ahead(job.id) for job in (running, urgent, batch, later)] == [0, 1, 2, 3]
    gate.set()
    for job in (running, urgent, batch, later):
        assert queue.wait(job.id, WAIT).state == "done"
    assert [name for kind, name in recorder.events if kind == "start"] == ["urgent", "batch", "later"]
    assert queue.ahead(urgent.id) == 0
    with pytest.raises(JobNotFound):
        queue.ahead("j9999")


def test_no_job_starts_while_the_queue_is_held_and_held_blocks_nest(queue):
    with queue.hold():
        with queue.hold():
            job = queue.submit("demo", quick)
        assert queue.wait(job.id, 0.2).state == "queued"  # the outer block still holds it
    assert queue.wait(job.id, WAIT).state == "done"


def test_a_job_says_whether_a_pause_lets_it_go_on_from_where_it_stopped(queue):
    with queue.hold():
        plain = queue.submit("demo", quick)
        midway = queue.submit("demo", quick, resume=Resume("demo", {}))
        shown = [queue.get(job.id).pausable for job in (plain, midway)]
        for job in (plain, midway):
            queue.cancel(job.id)
    assert shown == [False, True]
