"""Tests of queued_runs."""

from continuous_learning.core.scheduler import Job
from continuous_learning.web.api.models.queued_runs import place_in_line, queued_row, queued_rows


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
