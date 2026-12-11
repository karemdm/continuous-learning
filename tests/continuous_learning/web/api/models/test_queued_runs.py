"""Tests of queued_runs."""

from continuous_learning.core.scheduler import Job
from continuous_learning.web.api.models.queued_runs import queued_row, queued_rows


def job(job_id, kind="ml_train", state="queued", **params):
    created = "2026-12-01T10:00:00Z"
    return Job(job_id, kind, "cpu", "p0001", state, created, {"type": "classification", **params})


def test_a_queued_learning_is_a_run_without_a_number():
    row = queued_row(job("j0002", family="dinov2", variant="s", origin="auto"))
    assert row["job"] == "j0002" and row["seq"] is None and row["state"] == "queued"
    assert row["kind"] == "finetune" and row["family"] == "dinov2" and row["variant"] == "s"
    assert row["origin"] == "auto" and row["queued"] == "2026-12-01T10:00:00Z" and row["history"] == []
    assert queued_row(job("j0003", kind="learn_and_suggest"))["origin"] == "train"
    assert queued_row(job("j0003", kind="learn_and_suggest"))["kind"] == "memory"


def test_only_the_queued_learnings_of_the_type_without_a_log_are_listed():
    jobs = [
        job("j0006"),
        job("j0005", state="running"),
        job("j0004", kind="ml_predict"),
        job("j0003", type="detection"),
        job("j0002"),
        job("j0001", kind="learn_and_suggest"),
    ]
    rows = queued_rows(jobs, "classification", {"j0002"})
    assert [row["job"] for row in rows] == ["j0006", "j0001"]
