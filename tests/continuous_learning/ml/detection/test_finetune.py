import json
import threading

import numpy as np
import pytest

from continuous_learning.core.errors_ml import (
    FamilyNotTrainable,
    FamilyParamsInvalid,
    ModelNotCurrent,
    ModelNotFound,
    ModelNotPredictable,
    NotEnoughExamples,
)
from continuous_learning.core.errors_projects import DamagedFile, TypeNotFound
from continuous_learning.labeling.classes.label_index import LabelEntry
from continuous_learning.ml.detection import finetune as ft
from continuous_learning.ml.models import list_cards, version_dir, write_card
from continuous_learning.ml.promote import make_current
from continuous_learning.ml.runner import Limits
from continuous_learning.ml.versions import list_runs, read_answers, write_current

WAIT = 60
FAST = Limits(heartbeat=20.0, cancel_grace=5.0, exit_grace=5.0, poll=0.02)


def train(kit, **options):
    params = options.pop("params", {"epochs": 3})
    job = ft.submit_train(
        kit.scheduler,
        kit.images,
        kit.labels,
        kit.families,
        kit.components,
        kit.devices,
        kit.pid,
        device="cpu",
        params=params,
        limits=FAST,
        **options,
    )
    return job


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


def test_a_training_makes_a_version_with_its_card_weights_answers_and_history(train_kit):
    ids, truth = train_kit.populate(per_class=20, teach=8, references=10)
    job = train(train_kit)
    assert (job.kind, job.lane, job.params["variant"]) == (ft.TRAIN, "cpu", "tiny")
    done = train_kit.scheduler.wait(job.id, WAIT)
    assert done.state == "done", (done.error_code, done.error_params)
    result = done.result
    assert (result["model"], result["epochs_run"], result["best_epoch"]) == (1, 3, 3)
    assert result["measure"]["status"] == "measured" and result["measure"]["n"] == 30
    assert result["measure"]["accuracy"]["value"] > 0.9
    project = train_kit.images.projects.path_of(train_kit.pid)
    card = list_cards(project)[0]
    assert (card["family"], card["approach"], card["variant"]) == ("cls-finetune-timm", "finetune", "tiny")
    assert card["params"]["epochs"] == 3 and card["params"]["seed"] == 0
    assert [item["epoch"] for item in card["history"]] == [1, 2, 3]
    assert card["support"]["n"] == 24 and card["support"]["left_out"] == {}
    assert card["split"]["train"] + card["split"]["validation"] == 24 and card["split"]["validation"] >= 3
    assert card["classes"] == sorted(train_kit.class_ids) and card["component"]["id"] == "fakenet"
    assert (version_dir(project, 1) / ft.WEIGHTS_FILE).is_file() and card["artefact"]["bytes"] > 0
    answers = read_answers(project, 1)
    assert len(answers) == 36 and {answer["level"] for answer in answers.values()} <= {"likely", "uncertain"}
    assert card["suggested"]["n"] == 36 and card["env"]["torch"] == "fake"
    unlabelled = next(image for image in ids if image not in train_kit.labels.support(train_kit.pid))
    assert train_kit.labels.get(train_kit.pid, unlabelled).suggestions == ()  # never written automatically
    run = list_runs(project)[0]
    assert (run["job"], run["state"], run["model"], len(run["history"])) == (job.id, "done", 1, 3)
    assert not (train_kit.scheduler.workspace.root / "runs" / job.id).exists()


def test_classes_with_too_few_examples_are_left_out_and_two_classes_are_needed(train_kit):
    ids, truth = train_kit.populate(per_class=6, teach=0, references=0)
    for image_id in ids[:4] + ids[6:10] + ids[12:15]:  # 4, 4 and 3 examples
        train_kit.labels.set_class(train_kit.pid, image_id, truth[image_id], 0)
    done = train_kit.scheduler.wait(train(train_kit).id, WAIT)
    card = list_cards(train_kit.images.projects.path_of(train_kit.pid))[0]
    assert done.state == "done" and len(card["classes"]) == 2
    assert card["support"]["left_out"] == {train_kit.class_ids[2]: 3}


def test_too_few_examples_or_a_family_that_does_not_train_are_refused_before_queueing(train_kit):
    train_kit.populate(per_class=6, teach=3, references=0)
    with pytest.raises(NotEnoughExamples):
        train(train_kit)
    with pytest.raises(FamilyNotTrainable):
        train(train_kit, family_id="cls-memory-dinov2")
    with pytest.raises(FamilyParamsInvalid):
        train(train_kit, variant_id="huge")
    with pytest.raises(FamilyParamsInvalid):
        train(train_kit, params={"epochs": 0})
    with pytest.raises(FamilyParamsInvalid):
        train(train_kit, params={"image_size": 448})  # the fake component has 56 and 112 only
    with pytest.raises(TypeNotFound):
        train(train_kit, annotation_type="detection")
    assert train_kit.scheduler.list() == []


def test_a_cancel_stops_the_training_and_makes_no_version(train_kit):
    train_kit.populate(per_class=8, teach=6, references=0)
    job = train(train_kit, params={"epochs": 50, "patience": 0, "delay_ms": 200})
    project = train_kit.images.projects.path_of(train_kit.pid)
    while not list_runs(project) or not list_runs(project)[0].get("history"):
        threading.Event().wait(0.02)
    train_kit.scheduler.cancel(job.id)
    done = train_kit.scheduler.wait(job.id, WAIT)
    assert done.state == "cancelled"
    assert list_cards(project) == [] and list_runs(project)[0]["state"] == "cancelled"


def test_a_failed_training_is_logged(train_kit):
    ids, _ = train_kit.populate(per_class=6, teach=6, references=0)
    record = train_kit.images.load(train_kit.pid)[ids[0]]
    train_kit.images.original_path(ids[0], record.extension).unlink()
    done = train_kit.scheduler.wait(train(train_kit).id, WAIT)
    assert done.state == "failed" and done.error_code == "worker_error"
    assert list_runs(train_kit.images.projects.path_of(train_kit.pid))[0]["state"] == "failed"


def test_only_the_current_version_predicts_and_writes_suggestions(train_kit):
    ids, truth = train_kit.populate(per_class=12, teach=6, references=0)
    train_kit.scheduler.wait(train(train_kit).id, WAIT)
    with pytest.raises(ModelNotCurrent):
        predict(train_kit)
    applied = make_current(
        train_kit.scheduler, train_kit.images, train_kit.labels, train_kit.pid, "classification", 1
    )
    assert train_kit.scheduler.wait(applied.id, WAIT).result["suggested"] == 18
    job = predict(train_kit, device="cpu")
    assert (job.kind, job.params["model"]) == (ft.PREDICT, 1)
    done = train_kit.scheduler.wait(job.id, WAIT)
    assert done.state == "done" and done.result["suggested"] == 18 and done.result["current"] is True
    guess = train_kit.labels.get(train_kit.pid, ids[-1]).suggestions[0]
    assert guess["model"] == 1 and guess["class"] == truth[ids[-1]] and guess["run"] == job.id
    with pytest.raises(ModelNotCurrent):
        predict(train_kit, model=2)


def test_a_version_of_the_memory_family_is_not_run_again(train_kit):
    project = train_kit.images.projects.path_of(train_kit.pid)
    write_card(project, 1, {"type": "classification", "family": "cls-memory-dinov2"})
    write_current(project, "classification", 1)
    with pytest.raises(ModelNotPredictable):
        predict(train_kit)
    write_current(project, "classification", 5)
    with pytest.raises(ModelNotFound):
        predict(train_kit)


def test_answers_have_the_shape_of_a_suggestion_and_the_level_of_the_margin():
    scores = np.array([[0.7, 0.2, 0.1], [0.4, 0.35, 0.25]])
    answers = ft.guesses_from(["x", "y"], scores, ["a", "b", "c"], 0.3, 4, "j9")
    assert (
        answers["x"]["class"] == "a" and answers["x"]["level"] == "likely" and answers["x"]["margin"] == 0.5
    )
    assert answers["y"]["level"] == "uncertain" and [item["class"] for item in answers["y"]["top"]] == [
        "a",
        "b",
        "c",
    ]
    assert answers["x"]["near"] == [] and (answers["x"]["model"], answers["x"]["run"]) == (4, "j9")
    single = ft.guesses_from(["z"], np.array([[1.0]]), ["a"], float("inf"), 1, "j")
    assert single["z"]["margin"] == 1.0 and single["z"]["level"] == "uncertain"


def test_helpers_of_the_data():
    kept, left = ft.trainable_support({"i1": "a", "i2": "a", "i3": "b"}, 2)
    assert kept == {"i1": "a", "i2": "a"} and left == {"b": 1}
    assert ft.data_fingerprint("f", "v", {"i1": "a"}) != ft.data_fingerprint("f", "v", {"i1": "b"})
    entries = {
        "r1": LabelEntry("r1", 0, None, None, reference="a"),
        "r2": LabelEntry("r2", 0, None, None, reference="b"),
        "seen": LabelEntry("seen", 1, "a", "human", reference="a", seen=True),
        "free": None,
    }
    assert ft.unlabelled(entries) == ["r1", "r2", "free"]
    measured = ft.measure_answers({"r1": {"class": "a", "level": "likely"}}, entries, {})
    assert measured["n"] == 1 and measured["without_answer"] == 1


def test_scores_that_disagree_with_their_ids_are_refused(tmp_path):
    np.save(tmp_path / "scores.npy", np.zeros((2, 3), dtype=np.float32))
    (tmp_path / "scores.ids.json").write_text(json.dumps(["a"]))
    with pytest.raises(DamagedFile):
        ft.read_scores(tmp_path, "scores", 3)
    ids, scores = ft.read_scores(tmp_path, "validation", 3)
    assert ids == [] and scores.shape == (0, 3)
