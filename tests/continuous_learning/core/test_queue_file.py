import json
import logging
import os

import pytest

from continuous_learning.core import queue_file
from continuous_learning.core.errors_projects import DiskFull, UnsupportedFormatVersion
from continuous_learning.core.job import Job
from continuous_learning.core.job_entry import Entry
from continuous_learning.core.queue_file import prune, read_queue, write_queue
from continuous_learning.core.restart import Resume
from continuous_learning.core.storage import write_json


def stored_job(number, state, **extra):
    return {
        "id": f"j{number:04d}",
        "kind": "import_images",
        "lane": "light",
        "project": "p0001",
        "state": state,
        "created": "2026-01-01T00:00:00+00:00",
        "params": {},
        "progress": {"done": 1, "total": 3},
        **extra,
    }


def entry(number, state):
    return Entry(Job(f"j{number:04d}", "demo", "light", None, state, "2026-01-01T00:00:00+00:00", {}))


def full(path, data, **_):
    raise DiskFull(path)


@pytest.fixture
def path(tmp_path):
    return tmp_path / "queue.json"


def test_no_file_gives_no_jobs(path):
    assert read_queue(path) == ({}, False)


def test_waiting_and_running_jobs_end_interrupted_and_the_history_stays(path):
    jobs = [
        stored_job(1, "done", result={"counts": {"added": 1}}),
        stored_job(2, "failed", error_code="disk_full", error_params={"path": "x"}),
        stored_job(3, "running", started="2026-01-01T00:00:01+00:00"),
        stored_job(4, "queued"),
    ]
    write_json(path, {"format_version": 1, "jobs": jobs})
    entries, changed = read_queue(path)
    states = {key: (item.job.state, item.job.error_code) for key, item in entries.items()}
    assert changed and list(entries) == ["j0001", "j0002", "j0003", "j0004"]
    assert states["j0001"] == ("done", None) and states["j0002"] == ("failed", "disk_full")
    assert states["j0003"] == states["j0004"] == ("failed", "interrupted")
    assert entries["j0003"].job.finished and entries["j0004"].job.done == 1


def test_a_running_job_that_can_be_made_again_goes_back_to_the_queue_from_the_start(path):
    resume = {"name": "demo", "args": {}}
    progress = {"done": 5, "total": 9, "kept": 2}  # the next attempt tells what it keeps
    write_json(
        path, {"format_version": 1, "jobs": [stored_job(1, "running", resume=resume, progress=progress)]}
    )
    entries, changed = read_queue(path)
    job = entries["j0001"].job
    assert changed and (job.state, job.resumed, job.done, job.total, job.kept) == ("queued", 1, 0, 0, 0)
    assert entries["j0001"].resume == Resume("demo", {})


def test_an_export_waiting_at_the_restart_waits_again_and_a_started_one_ends_interrupted(path):
    resume = {"name": "demo", "args": {}, "midway": False}
    started = "2026-01-01T00:00:01+00:00"
    jobs = [stored_job(1, "running", resume=resume, started=started), stored_job(2, "queued", resume=resume)]
    write_json(path, {"format_version": 1, "jobs": jobs})
    entries, _ = read_queue(path)
    ran, waiting = entries["j0001"].job, entries["j0002"].job
    assert (ran.state, ran.error_code, ran.resumable) == ("failed", "interrupted", False)
    assert (waiting.state, waiting.resumed) == ("queued", 0)
    assert entries["j0002"].resume == Resume("demo", {}, midway=False)


def test_a_job_that_stopped_cleanly_keeps_its_crash_restart(path):
    resume = {"name": "demo", "args": {}}
    stopped = stored_job(
        1, "queued", resumed=1, crashes=0, resume=resume, earlier_seconds=15
    )  # a clean stop: resumed, no crash
    write_json(path, {"format_version": 1, "jobs": [stopped]})
    job = read_queue(path)[0]["j0001"].job
    assert (job.state, job.resumed, job.crashes, job.earlier_seconds) == ("queued", 1, 0, 15)
    job.state, job.started = "running", "2026-01-01T00:00:00+00:00"
    assert queue_file._recover(job, Resume("demo", {}), "2026-01-01T00:00:20+00:00")  # then one crash
    assert (job.state, job.resumed, job.crashes, job.earlier_seconds) == ("queued", 2, 1, 35)


def test_a_job_written_before_the_crash_counter_keeps_the_restart_it_already_used(path):
    resume = {"name": "demo", "args": {}}
    write_json(path, {"format_version": 1, "jobs": [stored_job(1, "running", resumed=1, resume=resume)]})
    job = read_queue(path)[0]["j0001"].job
    assert (job.state, job.error_code) == ("failed", "interrupted")  # no second restart
    assert Job.from_json(stored_job(2, "queued", resumed=2)).crashes == 2


def test_a_second_crash_ends_the_job_interrupted(path):
    resume = {"name": "demo", "args": {}}
    stored = stored_job(1, "running", resumed=1, crashes=1, resume=resume)
    write_json(path, {"format_version": 1, "jobs": [stored]})
    assert read_queue(path)[0]["j0001"].job.error_code == "interrupted"


def test_a_crash_adds_the_time_the_attempt_ran_up_to_the_last_write(path):
    resume = {"name": "demo", "args": {}}
    stored = stored_job(1, "running", resume=resume, started="2026-01-01T00:00:00+00:00")
    write_json(path, {"format_version": 1, "jobs": [stored]})
    os.utime(path, (1_767_240_030, 1_767_240_030))  # 2026-01-01T04:00:30Z
    job = read_queue(path)[0]["j0001"].job
    assert (job.started, job.earlier_seconds) == (None, 4 * 3600 + 30)


def test_a_running_job_a_person_asked_to_cancel_ends_cancelled(path):
    resume = {"name": "demo", "args": {}}
    write_json(
        path, {"format_version": 1, "jobs": [stored_job(1, "running", resume=resume, cancel_requested=True)]}
    )
    entries, changed = read_queue(path)
    job = entries["j0001"].job
    assert changed and job.state == "cancelled" and job.finished and job.cancel_requested


def test_finished_jobs_change_nothing(path):
    write_json(path, {"format_version": 1, "jobs": [stored_job(1, "done")]})
    assert read_queue(path)[1] is False


def test_a_damaged_file_is_moved_aside_and_gives_no_jobs(path, caplog):
    path.write_text("{ not json", encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger=queue_file.LOGGER.name):
        assert read_queue(path) == ({}, False)
    assert (
        not path.exists() and path.with_name("queue.damaged.json").read_text(encoding="utf-8") == "{ not json"
    )
    assert "damaged" in caplog.text


def test_a_file_with_a_broken_job_is_moved_aside(path):
    write_json(path, {"format_version": 1, "jobs": [{"id": "j0001"}]})
    assert read_queue(path) == ({}, False)
    assert path.with_name("queue.damaged.json").is_file()


def test_a_file_from_a_newer_version_is_left_alone(path):
    write_json(path, {"format_version": 99, "jobs": []})
    with pytest.raises(UnsupportedFormatVersion):
        read_queue(path)
    assert path.is_file()


def test_a_file_without_devices_or_phase_still_reads(path):
    old = stored_job(1, "done")
    write_json(path, {"format_version": 1, "jobs": [old]})
    job = read_queue(path)[0]["j0001"].job
    assert job.device is None and job.phase is None and job.state == "done"
    old["progress"]["phase"] = "write"
    write_json(path, {"format_version": 1, "jobs": [old]})
    assert read_queue(path)[0]["j0001"].job.phase == "write"


def test_the_written_file_reads_back(path):
    entries = {"j0001": entry(1, "done"), "j0002": entry(2, "cancelled")}
    write_queue(path, entries)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["format_version"] == 1 and [item["id"] for item in data["jobs"]] == ["j0001", "j0002"]
    assert [item.job.state for item in read_queue(path)[0].values()] == ["done", "cancelled"]


def test_a_failing_write_is_logged_and_raises_nothing(path, monkeypatch, caplog):
    monkeypatch.setattr(queue_file, "write_json", full)
    with caplog.at_level(logging.ERROR, logger=queue_file.LOGGER.name):
        write_queue(path, {"j0001": entry(1, "done")})
    assert "could not write" in caplog.text and not path.exists()


def test_prune_forgets_the_oldest_finished_jobs_and_never_the_active_ones(monkeypatch):
    monkeypatch.setattr(queue_file, "RETAIN", 1)
    entries = {f"j000{n}": entry(n, state) for n, state in enumerate(["done", "queued", "failed", "done"], 1)}
    prune(entries)
    assert list(entries) == ["j0002", "j0004"]
