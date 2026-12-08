"""A rejection is never an example: the support is the same with and without it, whatever was rejected.

In the anomaly type the support is what builds the bank of Normal images, so a rejection never enters it.
"""

import numpy as np
import pytest

from continuous_learning.core.storage import write_json
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.media.image_records import ImageRecord
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.classes.review import ReviewOp
from continuous_learning.labeling.labels import Labels
from continuous_learning.labeling.shapes.mask_review import MaskGuess
from continuous_learning.labeling.shapes.shapes import MASK, ShapeInput
from continuous_learning.projects.classes import Classes
from continuous_learning.projects.projects import Projects

IDS = [f"{number:016x}" for number in range(4)]


@pytest.fixture
def setup(tmp_path):
    with Workspace.open(tmp_path / "ws") as workspace:
        projects = Projects(workspace)
        project = projects.create("P")
        classes = Classes(projects)
        for name in ("A", "B", "C"):
            classes.add(project.id, name)
        records = {
            image_id: ImageRecord(image_id, f"{image_id}.jpg", (), ".jpg", "x", 1, 1, 1, "2026-01-01", "g")
            for image_id in IDS
        }
        write_json(
            projects.path_of(project.id) / "images.json",
            {"format_version": 1, "images": {key: value.to_json() for key, value in records.items()}},
        )
        yield Labels(projects, Images(projects)), project.id


def test_rejected_suggestions_never_become_examples(setup):
    labels, pid = setup
    labels.set_class(pid, IDS[0], "c001", 0)
    before = labels.support(pid)
    guess = {"score": 0.9, "level": "likely", "model": 1, "run": "j1"}
    labels.suggest_many(pid, [(image_id, {**guess, "class": "c002"}) for image_id in IDS[1:]])
    for image_id in IDS[1:]:
        labels.review(pid, image_id, 0, [ReviewOp("s1", "reject")])
    assert labels.support(pid) == before == {IDS[0]: "c001"}
    assert labels.support(pid, include_batch_accepted=True) == before


def test_a_rejected_anomaly_suggestion_never_becomes_an_example(setup):
    labels, pid = setup
    labels.projects.add_type(pid, "anomaly")
    found = labels.projects.get(pid).classes_of("anomaly")
    normal = next(item.id for item in found if item.reserved)
    defect = next(item.id for item in found if not item.reserved)
    labels.set_class(pid, IDS[0], normal, 0, annotation_type="anomaly")
    before = labels.support(pid, annotation_type="anomaly")
    guess = {"score": 0.9, "level": "likely", "model": 1, "run": "j1"}
    sides = [defect, normal, defect]
    labels.suggest_many(
        pid,
        [(image_id, {**guess, "class": side}) for image_id, side in zip(IDS[1:], sides, strict=True)],
        annotation_type="anomaly",
    )
    for image_id in IDS[1:]:
        labels.review(pid, image_id, 0, [ReviewOp("s1", "reject")], annotation_type="anomaly")
    assert labels.support(pid, annotation_type="anomaly") == before == {IDS[0]: normal}


def test_a_rejected_mask_suggestion_never_becomes_an_example(setup):
    labels, pid = setup
    labels.projects.add_type(pid, "segmentation")
    Classes(labels.projects).add(pid, "Cell", annotation_type="segmentation")
    kept = [ShapeInput(None, "c004", MASK, mask=np.ones((1, 1), dtype=bool))]
    labels.set_shapes(pid, IDS[0], kept, 0, annotation_type="segmentation", complete=True)
    before = labels.shape_dataset(pid)
    guesses = [MaskGuess("c004", np.ones((1, 1), dtype=bool), 0.9, "likely")]
    answers = [(image_id, guesses, 1, "j1") for image_id in IDS[1:]]
    labels.suggest_masks_many(pid, answers, kind="mask", annotation_type="segmentation")
    for image_id in IDS[1:]:
        labels.review(pid, image_id, 0, [ReviewOp("s1", "reject")], annotation_type="segmentation")
    assert labels.shape_dataset(pid) == before
    assert [line["image_id"] for line in before] == [IDS[0]]
