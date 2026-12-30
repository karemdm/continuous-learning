"""Tests of detection.predict."""

from functools import partial

import pytest
from tests.continuous_learning.ml.detection.conftest import FAST, add_region_version

from continuous_learning.core.errors_ml import (
    ModelNotCurrent,
    ModelNotPredictable,
)
from continuous_learning.ml.detection import predict
from continuous_learning.ml.versions.models import version_dir, write_card
from continuous_learning.ml.versions.promote import make_current
from continuous_learning.ml.versions.versions import write_current

WAIT = 60


def test_making_the_version_current_writes_box_suggestions_and_predict_refreshes_them(kit):
    found = kit.populate(teach=6, references=2, unlabelled=2)
    kit.scheduler.wait(kit.train().id, WAIT)
    with pytest.raises(ModelNotCurrent):  # while none is current only the newest version answers
        predict.submit_predict(
            kit.scheduler, kit.images, kit.labels, kit.families, kit.devices, kit.pid, model=2
        )
    applied = make_current(kit.scheduler, kit.images, kit.labels, kit.pid, "detection", 1)
    assert kit.scheduler.wait(applied.id, WAIT).result["suggested"] == 0  # the live loop wrote them already
    kit.scheduler.wait(kit.train().id, WAIT)  # a version made after the current one writes nothing
    assert {
        item["model"]
        for item in kit.labels.get(kit.pid, found["unlabelled"][0], annotation_type="detection").suggestions
    } == {1}
    target = found["unlabelled"][0]
    suggestions = kit.labels.get(kit.pid, target, annotation_type="detection").suggestions
    assert suggestions and {item["kind"] for item in suggestions} == {"box"}
    assert {item["model"] for item in suggestions} == {1}
    kit.labels.set_boxes(kit.pid, found["unlabelled"][1], kit.boxes(0), 0)  # labelled since: left alone
    job = predict.submit_predict(
        kit.scheduler, kit.images, kit.labels, kit.families, kit.devices, kit.pid, device="cpu", limits=FAST
    )
    done = kit.scheduler.wait(job.id, WAIT)
    assert done.state == "done", (done.error_code, done.error_params)
    assert done.result["predicted"] == 3 and done.result["current"] is True
    after = kit.labels.get(kit.pid, target, annotation_type="detection").suggestions
    assert {item["run"] for item in after} == {job.id}


def test_two_predictions_asked_at_once_queue_one_job_that_both_follow(kit, at_once):
    kit.populate(teach=6, references=2, unlabelled=2)
    kit.scheduler.wait(kit.train().id, WAIT)
    write_current(kit.project_dir, "detection", 1)
    ask = partial(
        predict.submit_predict, kit.scheduler, kit.images, kit.labels, kit.families, kit.devices, kit.pid
    )
    with kit.scheduler.hold():
        jobs = at_once(kit.scheduler, ask)
    assert len(jobs) == 2 and jobs[0].id == jobs[1].id
    assert [job.kind for job in kit.scheduler.list(kit.pid)].count(predict.PREDICT) == 1
    kit.scheduler.wait(jobs[0].id, WAIT)


def test_a_prediction_after_another_version_became_current_writes_nothing(kit, monkeypatch):
    kit.populate(teach=6, references=0, unlabelled=2)
    kit.scheduler.wait(kit.train().id, WAIT)
    write_current(kit.project_dir, "detection", 1)
    monkeypatch.setattr(predict, "writes_suggestions", lambda *_: False)
    job = predict.submit_predict(kit.scheduler, kit.images, kit.labels, kit.families, kit.devices, kit.pid)
    done = kit.scheduler.wait(job.id, WAIT)
    assert done.result["suggested"] == 0 and done.result["current"] is False


def test_a_version_without_artefact_or_of_another_family_does_not_predict(kit):
    kit.populate(teach=2, references=0, unlabelled=0)
    (version_dir(kit.project_dir, 1)).mkdir(parents=True)
    card = {"type": "detection", "family": "fake-detect", "variant": "mean", "params": {}, "artefact": {}}
    write_card(kit.project_dir, 1, card)
    write_current(kit.project_dir, "detection", 1)
    with pytest.raises(ModelNotPredictable):
        predict.submit_predict(kit.scheduler, kit.images, kit.labels, kit.families, kit.devices, kit.pid)


def test_the_current_derived_version_predicts_again_on_its_recorded_source(kit):
    found = kit.populate(teach=12, references=12, unlabelled=3)
    add_region_version(kit)
    done = kit.scheduler.wait(kit.train(family_id="det-derived-regions").id, WAIT)
    number = done.result["model"]
    write_current(kit.project_dir, "detection", number)
    job = predict.submit_predict(kit.scheduler, kit.images, kit.labels, kit.families, kit.devices, kit.pid)
    again = kit.scheduler.wait(job.id, WAIT)
    assert again.state == "done", (again.error_code, again.error_params)
    assert again.result["predicted"] == len(found["unlabelled"]) + len(found["references"])


def test_a_prediction_cancelled_while_the_worker_runs_reports_it_and_writes_nothing(kit, monkeypatch):
    kit.populate(teach=6, references=0, unlabelled=2)
    kit.scheduler.wait(kit.train().id, WAIT)
    write_current(kit.project_dir, "detection", 1)
    monkeypatch.setattr(predict, "run_operation", lambda *_: None)
    job = predict.submit_predict(kit.scheduler, kit.images, kit.labels, kit.families, kit.devices, kit.pid)
    done = kit.scheduler.wait(job.id, WAIT)
    assert done.result == {"cancelled": True, "model": 1}
