"""A label that a person made is never overwritten by a model.

Guesses of a model live in ``suggestions``, apart from the labels. Whatever a model job writes, the class of
the image, its provenance and its revision stay as the person left them, and a bulk acceptance of guesses
(``accepted_batch``) is refused over a label that a person made or reviewed.
"""

import json

import pytest

from continuous_learning.core.errors_labels import InvalidProvenance, LabelProtected
from continuous_learning.core.storage import write_json
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.media.image_records import ImageRecord
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.labels import Labels
from continuous_learning.projects.classes import Classes
from continuous_learning.projects.projects import Projects

IMAGE = "a" * 16


@pytest.fixture
def setup(tmp_path):
    with Workspace.open(tmp_path / "ws") as workspace:
        projects = Projects(workspace)
        project = projects.create("P")
        classes = Classes(projects)
        classes.add(project.id, "A")
        classes.add(project.id, "B")
        record = ImageRecord(IMAGE, "a.jpg", (), ".jpg", "x", 1, 1, 1, "2026-01-01", "g")
        write_json(
            projects.path_of(project.id) / "images.json",
            {"format_version": 1, "images": {IMAGE: record.to_json()}},
        )
        yield Labels(projects, Images(projects)), project.id


def test_a_model_suggestion_never_overwrites_a_human_label(setup):
    labels, pid = setup
    human = labels.set_class(pid, IMAGE, "c001", 0)
    for round_number in range(3):
        labels.suggest(pid, IMAGE, "c002", 0.99, round_number, f"r{round_number}")
    after = labels.get(pid, IMAGE)
    assert after.image_classes == human.image_classes
    assert (after.rev, after.updated) == (human.rev, human.updated)
    assert after.class_label.source == "human"
    assert after.suggestions[0]["class"] == "c002"
    stored = json.loads(labels.path_of(pid, IMAGE).read_text(encoding="utf-8"))
    assert [item["source"] for item in stored["image_classes"]] == ["human"]


def test_a_model_can_not_be_the_source_of_a_label(setup):
    labels, pid = setup
    for source in ("model", "rejected"):
        with pytest.raises(InvalidProvenance):
            labels.set_class(pid, IMAGE, "c001", 0, source)
    assert labels.get(pid, IMAGE).state == "unlabeled"


@pytest.mark.parametrize("source", ["human", "corrected", "confirmed"])
def test_a_bulk_acceptance_is_refused_over_a_label_a_person_made_or_reviewed(setup, source):
    labels, pid = setup
    labels.set_class(pid, IMAGE, "c001", 0, source)
    with pytest.raises(LabelProtected):
        labels.set_class(pid, IMAGE, "c002", 1, "accepted_batch")
    assert labels.get(pid, IMAGE).class_label.class_id == "c001"


def test_a_batch_of_guesses_never_touches_a_label_a_person_made(setup):
    labels, pid = setup
    human = labels.set_class(pid, IMAGE, "c001", 0, "corrected")
    guess = {"class": "c002", "score": 0.99, "level": "likely", "model": 1, "run": "j1"}
    assert labels.suggest_many(pid, [(IMAGE, guess)]) == 0
    after = labels.get(pid, IMAGE)
    assert after == human and after.suggestions == ()
    stored = json.loads(labels.path_of(pid, IMAGE).read_text(encoding="utf-8"))
    assert [item["source"] for item in stored["image_classes"]] == ["corrected"]
