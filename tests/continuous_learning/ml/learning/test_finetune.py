"""Tests of learning.finetune."""

import threading
from functools import partial

import pytest

from continuous_learning.core.errors_ml import (
    FamilyNotTrainable,
    FamilyParamOutOfRange,
    FamilyParamsInvalid,
    ModelNotCurrent,
    ModelNotFound,
    ModelNotPredictable,
    NotEnoughExamples,
)
from continuous_learning.core.errors_projects import TypeNotFound
from continuous_learning.labeling.classes.review import LEVELS
from continuous_learning.ml.core import train_run
from continuous_learning.ml.core.runner import Limits
from continuous_learning.ml.learning import finetune as ft
from continuous_learning.ml.measure.likely_choice import write_choice
from continuous_learning.ml.versions.models import list_cards, version_card, write_card
from continuous_learning.ml.versions.promote import make_current
from continuous_learning.ml.versions.versions import list_runs, read_current, run_summary, write_current
from continuous_learning.web.api.job_schemas import job_out

WAIT = 60

FAST = Limits(heartbeat=20.0, cancel_grace=5.0, exit_grace=5.0, poll=0.02)


def predict(kit, **options):
    return ft.submit_predict(
        kit.scheduler,
        kit.images,
        kit.labels,
        kit.families,
        kit.components,
        kit.devices,
        kit.pid,
        limits=FAST,
        **options,
    )


def test_classes_with_too_few_examples_are_left_out_and_two_classes_are_needed(train_kit):
    ids, truth = train_kit.populate(per_class=6, teach=0, references=0)
    for image_id in ids[:4] + ids[6:10] + ids[12:15]:  # 4, 4 and 3 examples
        train_kit.labels.set_class(train_kit.pid, image_id, truth[image_id], 0)
    done = train_kit.scheduler.wait(train_kit.train().id, WAIT)
    card = list_cards(train_kit.images.projects.path_of(train_kit.pid))[0]
    assert done.state == "done" and len(card["classes"]) == 2
    assert card["support"]["left_out"] == {train_kit.class_ids[2]: 3}
    # a fine-tuned classification version records its licences like every other type
    assert card["licences"] and card["research_only"] is False


def test_too_few_examples_or_a_family_that_does_not_train_are_refused_before_queueing(train_kit):
    train_kit.populate(per_class=6, teach=3, references=0)
    with pytest.raises(NotEnoughExamples):
        train_kit.train()
    with pytest.raises(FamilyNotTrainable):
        train_kit.train(family_id="cls-memory-dinov2")
    with pytest.raises(FamilyParamsInvalid):
        train_kit.train(variant_id="huge")
    with pytest.raises(FamilyParamOutOfRange):
        train_kit.train(params={"epochs": 0})
    with pytest.raises(FamilyParamsInvalid):
        train_kit.train(params={"image_size": 448})  # the fake component has 56 and 112 only
    with pytest.raises(TypeNotFound):
        train_kit.train(annotation_type="detection")
    assert train_kit.scheduler.list() == []


def test_a_cancel_stops_the_training_and_makes_no_version(train_kit):
    train_kit.populate(per_class=8, teach=6, references=0)
    job = train_kit.train(params={"epochs": 50, "patience": 0, "delay_ms": 200})
    project = train_kit.images.projects.path_of(train_kit.pid)
    while not list_runs(project) or not list_runs(project)[0].get("history"):
        threading.Event().wait(0.02)
    train_kit.scheduler.cancel(job.id)
    done = train_kit.scheduler.wait(job.id, WAIT)
    assert done.state == "cancelled"
    assert list_cards(project) == [] and list_runs(project)[0]["state"] == "cancelled"


def test_a_failed_training_is_logged(train_kit):
    ids, _ = train_kit.populate(per_class=6, teach=6, references=0)
    records = train_kit.images.load(train_kit.pid)
    for image_id in ids:  # whichever side of the split they are on
        train_kit.images.original_path(image_id, records[image_id].extension).unlink()
    done = train_kit.scheduler.wait(train_kit.train().id, WAIT)
    assert done.state == "failed" and done.error_code == "worker_error"
    assert list_runs(train_kit.images.projects.path_of(train_kit.pid))[0]["state"] == "failed"


def test_two_trainings_asked_at_once_queue_one_job_and_other_settings_queue_another(train_kit, at_once):
    train_kit.populate(per_class=12, teach=6, references=0)
    with train_kit.scheduler.hold():
        jobs = at_once(train_kit.scheduler, train_kit.train)
        other = train_kit.train(params={"epochs": 4})
    assert len(jobs) == 2 and jobs[0].id == jobs[1].id
    assert other.id != jobs[0].id
    assert job_out(other).params["settings"]  # the jobs list can show it
    assert [job.kind for job in train_kit.scheduler.list(train_kit.pid)].count(train_run.TRAIN) == 2
    train_kit.scheduler.wait(other.id, WAIT)


def test_two_predictions_asked_at_once_queue_one_job_that_both_follow(train_kit, at_once):
    train_kit.populate(per_class=12, teach=6, references=0)
    train_kit.scheduler.wait(train_kit.train().id, WAIT)
    write_current(train_kit.images.projects.path_of(train_kit.pid), "classification", 1)
    with train_kit.scheduler.hold():
        jobs = at_once(train_kit.scheduler, partial(predict, train_kit, device="cpu"))
    assert len(jobs) == 2 and jobs[0].id == jobs[1].id
    assert [job.kind for job in train_kit.scheduler.list(train_kit.pid)].count(train_run.PREDICT) == 1
    train_kit.scheduler.wait(jobs[0].id, WAIT)


def test_a_training_in_the_live_loop_writes_its_suggestions_and_a_pinned_current_keeps_them(train_kit):
    ids, _ = train_kit.populate(per_class=12, teach=6, references=0)
    first = train_kit.scheduler.wait(train_kit.train().id, WAIT)
    guess = train_kit.labels.get(train_kit.pid, ids[-1]).suggestions[0]
    assert (guess["model"], guess["run"]) == (1, first.id)
    write_current(train_kit.images.projects.path_of(train_kit.pid), "classification", 1)
    train_kit.scheduler.wait(train_kit.train(params={"epochs": 2}).id, WAIT)
    assert train_kit.labels.get(train_kit.pid, ids[-1]).suggestions[0]["model"] == 1


def test_only_the_current_version_predicts_and_writes_suggestions(train_kit):
    ids, truth = train_kit.populate(per_class=12, teach=6, references=0)
    train_kit.scheduler.wait(train_kit.train().id, WAIT)
    with pytest.raises(ModelNotCurrent):  # while none is current only the newest version answers
        predict(train_kit, model=2)
    applied = make_current(
        train_kit.scheduler, train_kit.images, train_kit.labels, train_kit.pid, "classification", 1
    )
    assert train_kit.scheduler.wait(applied.id, WAIT).result["suggested"] == 18
    job = predict(train_kit, device="cpu")
    assert (job.kind, job.params["model"]) == (train_run.PREDICT, 1)
    done = train_kit.scheduler.wait(job.id, WAIT)
    assert done.state == "done" and done.result["suggested"] == 18 and done.result["current"] is True
    guess = train_kit.labels.get(train_kit.pid, ids[-1]).suggestions[0]
    assert guess["model"] == 1 and guess["class"] == truth[ids[-1]] and guess["run"] == job.id
    with pytest.raises(ModelNotCurrent):
        predict(train_kit, model=2)


def test_while_no_version_is_current_the_newest_one_predicts_without_becoming_current(train_kit):
    ids, truth = train_kit.populate(per_class=12, teach=6, references=0)
    train_kit.scheduler.wait(train_kit.train().id, WAIT)
    job = predict(train_kit, device="cpu")
    done = train_kit.scheduler.wait(job.id, WAIT)
    assert (job.params["model"], done.state, done.result["suggested"]) == (1, "done", 18)
    assert train_kit.labels.get(train_kit.pid, ids[-1]).suggestions[0]["run"] == job.id
    assert read_current(train_kit.images.projects.path_of(train_kit.pid), "classification") is None


def test_a_fine_tuned_version_keeps_the_likely_level_it_used_on_its_card(train_kit):
    train_kit.populate(per_class=12, teach=6, references=0)
    first = train_kit.scheduler.wait(train_kit.train().id, WAIT)
    assert first.state == "done"
    card = list_cards(train_kit.images.projects.path_of(train_kit.pid), "classification")[0]
    assert card["likely_level"]["source"] == "own" and card["likely_level"]["target"] is None
    choice = {"level": 0.3, "target": 0.9, "n": 20, "accuracy": {"value": 1, "low": 0.9, "high": 1}}
    write_choice(
        train_kit.images.projects.path_of(train_kit.pid),
        1,
        {**choice, "measured": 40, "chosen_at": "2026-12-01T00:00:00Z"},
    )
    second = train_kit.scheduler.wait(train_kit.train().id, WAIT)
    assert second.state == "done"
    used = version_card(train_kit.images.projects.path_of(train_kit.pid), "classification", 2)["likely_level"]
    assert used["target"] == 0.9 and used["from_model"] == 1 and used["reason"] == "not_enough_data"


def test_a_version_of_the_memory_family_is_not_run_again(train_kit):
    project = train_kit.images.projects.path_of(train_kit.pid)
    write_card(project, 1, {"type": "classification", "family": "cls-memory-dinov2"})
    write_current(project, "classification", 1)
    with pytest.raises(ModelNotPredictable):
        predict(train_kit)
    write_current(project, "classification", 5)
    with pytest.raises(ModelNotFound):
        predict(train_kit)


def test_a_batch_halved_to_fit_is_kept_on_the_card_and_the_run_gives_the_batch_used(train_kit):
    train_kit.populate(per_class=8, teach=6, references=0)
    done = train_kit.scheduler.wait(
        train_kit.train(params={"epochs": 2, "batch_size": 8, "fits": 2}).id, WAIT
    )
    assert done.state == "done", (done.error_code, done.error_params)
    project = train_kit.images.projects.path_of(train_kit.pid)
    card = list_cards(project)[0]
    assert card["params"]["batch_size"] == 8 and card["warnings"] == 2  # 8, then 4, then 2
    assert card["warned"] == [{"code": "batch_reduced", "params": {"batch_size": 2, "asked": 8}, "count": 2}]
    row = run_summary(list_runs(project)[0], {card["number"]: card})
    assert row["params"]["batch_size"] == 8 and row["params_used"] == {"batch_size": 2}
    assert row["warned"] == card["warned"]


def test_the_card_counts_only_the_suggestions_label_shows(train_kit):
    # the card counted the images kept to measure too, whose suggestions Label hides
    train_kit.populate(per_class=12, teach=6, references=3)
    assert train_kit.scheduler.wait(train_kit.train().id, WAIT).state == "done"
    suggested = list_cards(train_kit.images.projects.path_of(train_kit.pid))[0]["suggested"]
    assert suggested["n"] == len(train_kit.class_ids) * 3
    assert sum(suggested[level] for level in LEVELS) == suggested["n"]
