from functools import partial

import pytest

from continuous_learning.core.scheduler import LIGHT
from continuous_learning.ml.curation import label_check_job
from continuous_learning.ml.curation.label_check import LabelCheck
from continuous_learning.ml.curation.label_check_job import (
    LABEL_CHECK_JOB,
    CheckCancelled,
    report_progress,
    run_label_check,
    submit_label_check,
)
from continuous_learning.ml.curation.label_check_store import CheckInputs, StoredCheck


class Context:
    def __init__(self, stop=False):
        self.stop = stop
        self.seen = []

    def cancelled(self):
        return self.stop

    def progress(self, done, total, unit):
        self.seen.append((done, total, unit))


def test_the_progress_is_reported_in_images_and_a_cancel_stops_the_check():
    context = Context()
    report_progress(context, 3, 9)
    assert context.seen == [(3, 9, "images")]
    with pytest.raises(CheckCancelled):
        report_progress(Context(stop=True), 3, 9)


def test_the_job_answers_what_it_found_or_that_it_was_cancelled(monkeypatch):
    monkeypatch.setattr(label_check_job, "check_inputs", lambda *_: None)
    assert run_label_check(None, None, "p1", "classification", Context()) == {
        "checked": 0,
        "suspects": 0,
        "cancelled": False,
    }
    monkeypatch.setattr(label_check_job, "check_inputs", lambda *_: CheckInputs({}, "s"))

    def stopped(images, project_id, annotation_type, inputs, report):
        report(1, 2)

    monkeypatch.setattr(label_check_job, "run_check", stopped)
    assert run_label_check(None, None, "p1", "classification", Context(stop=True))["cancelled"] is True
    monkeypatch.setattr(label_check_job, "run_check", lambda *_: StoredCheck("s", LabelCheck(True, 40, ())))
    assert run_label_check(None, None, "p1", "classification", Context()) == {
        "checked": 40,
        "suspects": 0,
        "cancelled": False,
    }


def test_two_checks_asked_at_once_queue_one_job_that_both_follow(idle_queue, at_once):
    jobs = at_once(idle_queue, partial(submit_label_check, idle_queue, None, None, "p1", "anomaly"))
    assert len(jobs) == 2 and jobs[0].id == jobs[1].id
    queued = [(job.kind, job.params, job.lane) for job in idle_queue.list("p1")]
    assert queued == [(LABEL_CHECK_JOB, {"type": "anomaly"}, LIGHT)]
