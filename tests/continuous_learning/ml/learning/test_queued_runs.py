"""Tests of queued_runs."""

from continuous_learning.core.job import Job
from continuous_learning.ml.learning.queued_runs import (
    embedding_starts,
    forget_attempt,
    live_progress,
    old_attempts,
    place_in_line,
    queued_row,
    queued_rows,
)


def job(job_id, kind="ml_train", state="queued", lane="cpu", **params):
    created = "2026-12-01T10:00:00Z"
    return Job(job_id, kind, lane, "p0001", state, created, {"type": "classification", **params})


def test_a_queued_learning_is_a_run_without_a_number():
    row = queued_row(job("j0002", family="dinov2", variant="s", origin="auto"), 2)
    assert row["job"] == "j0002" and row["seq"] is None and row["state"] == "queued" and row["place"] == 2
    assert row["kind"] == "finetune" and row["family"] == "dinov2" and row["variant"] == "s"
    assert row["origin"] == "auto" and row["queued"] == "2026-12-01T10:00:00Z" and row["history"] == []
    assert queued_row(job("j0003", kind="learn_and_suggest"), 1)["origin"] == "train"
    assert queued_row(job("j0003", kind="learn_and_suggest"), 1)["kind"] == "memory"


def test_only_the_queued_learnings_of_the_type_without_a_log_are_listed():
    jobs = [
        job("j0006"),
        job("j0005", state="running"),
        job("j0004", kind="ml_predict"),
        job("j0003", type="detection"),
        job("j0002"),
        job("j0001", kind="learn_and_suggest"),
    ]
    rows = queued_rows(jobs, "classification", {"j0002"}, jobs)
    assert [row["job"] for row in rows] == ["j0006", "j0001"]
    assert [row["place"] for row in rows] == [5, 1]  # j0005 runs: it is not in line


def test_the_place_counts_the_queued_jobs_before_it_in_its_lane_only():
    line = [job("j0004"), job("j0003", lane="light"), job("j0002"), job("j0001", state="running")]
    assert [place_in_line(item, line) for item in line[:3]] == [2, 1, 1]
    assert place_in_line(job("j0009"), line) == 1  # not in the line read: first


def test_a_restarted_job_keeps_the_log_of_its_first_attempt_only_until_the_new_one_logs():
    log = [{"job": "j0001", "started": "2026-12-01T10:00:05+00:00"}]
    waiting = job("j0001", state="queued")
    waiting.resumed = 1
    assert old_attempts([waiting], log) == {"j0001"}
    loading = job("j0001", state="running")
    loading.resumed, loading.started = 1, "2026-12-01T10:05:00+00:00"
    assert old_attempts([loading], log) == {"j0001"}  # it began after the log was written
    loading.started = "2026-12-01T10:00:01+00:00"
    assert old_attempts([loading], log) == set()  # the new attempt wrote its own log
    loading.resumed = 0
    assert old_attempts([loading], log) == set()  # never restarted
    assert old_attempts([waiting], []) == set()  # no log at all


def test_what_an_ended_attempt_did_is_forgotten():
    row = forget_attempt(
        {"job": "j1", "history": [{"epoch": 1}], "epochs": 1, "step": "finding", "state": "running"}
    )
    assert row == {"job": "j1", "history": [], "epochs": 0, "step": None, "state": "running"}


def test_a_running_learning_gives_its_count_time_left_and_whether_a_cancel_was_asked():
    running = job("j0002", state="running")
    running.done, running.total, running.phase, running.eta_seconds = 2, 31, "predict", 1818
    running.cancel_requested = True
    found = live_progress([job("j0003"), running])
    assert found == {
        "j0002": {
            "progress": {"done": 2, "total": 31, "unit": "items", "phase": "predict", "kept": 0},
            "eta_seconds": 1818,
            "cancel_requested": True,
        }
    }


def test_a_learning_starts_when_the_embedding_that_queued_it_started():
    embed = job("j0002", kind="ml_embed", state="done")
    embed.started, embed.result = "2026-12-01T10:00:05Z", {"next_job": "j0003"}
    learn = job("j0003", kind="learn_and_suggest", state="done")
    learn.started = "2026-12-01T10:03:10Z"
    alone = job("j0004", kind="ml_embed", state="done")
    alone.started, alone.result = "2026-12-01T10:05:00Z", {"images": 4}  # queued nothing
    assert embedding_starts([embed, learn, alone]) == {"j0003": "2026-12-01T10:00:05Z"}
