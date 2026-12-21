"""Tests of core.finetune_data."""

import json

import numpy as np
import pytest

from continuous_learning.core.errors_projects import DamagedFile
from continuous_learning.labeling.classes.label_index import LabelEntry
from continuous_learning.ml.core import train_run
from continuous_learning.ml.core.finetune_data import measure_answers
from continuous_learning.ml.core.runner import Limits
from continuous_learning.ml.learning import finetune as ft
from continuous_learning.ml.versions.models import list_cards, version_dir
from continuous_learning.ml.versions.versions import list_runs, read_answers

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


def test_a_training_makes_a_version_with_its_card_weights_answers_and_history(train_kit):
    ids, truth = train_kit.populate(per_class=20, teach=8, references=10)
    job = train(train_kit)
    assert (job.kind, job.lane, job.params["variant"]) == (train_run.TRAIN, "cpu", "tiny")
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
    # the card counts the suggestions Label shows: the 30 images kept to measure are left out
    assert card["suggested"]["n"] == 36 - 30 and card["env"]["torch"] == "fake"
    unlabelled = next(image for image in ids if image not in train_kit.labels.support(train_kit.pid))
    assert train_kit.labels.get(train_kit.pid, unlabelled).suggestions == ()  # never written automatically
    run = list_runs(project)[0]
    assert (run["job"], run["state"], run["model"], len(run["history"])) == (job.id, "done", 1, 3)
    assert not (train_kit.scheduler.workspace.root / "runs" / job.id).exists()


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


def test_scores_that_disagree_with_their_ids_are_refused(tmp_path):
    np.save(tmp_path / "scores.npy", np.zeros((2, 3), dtype=np.float32))
    (tmp_path / "scores.ids.json").write_text(json.dumps(["a"]))
    with pytest.raises(DamagedFile):
        ft.read_scores(tmp_path, "scores", 3)
    ids, scores = ft.read_scores(tmp_path, "validation", 3)
    assert ids == [] and scores.shape == (0, 3)


def test_every_class_of_the_version_is_in_the_measure_of_its_answers():
    entries = {"r1": LabelEntry("r1", 0, None, None, reference="a")}
    found = measure_answers({"r1": {"class": "a", "level": "likely"}}, entries, {}, [], ["a", "b"])
    assert [(row["class"], row["n"], row["enough"]) for row in found["classes"]] == [
        ("a", 1, False),
        ("b", 0, False),
    ]
