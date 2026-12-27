"""A reference label never teaches: it is kept to measure and the support does not read it.

Whatever the import keeps as reference (all of it or the rest after teaching from a few), the class of the
image, the support and the revision stay as they were, and only an explicit promotion turns a reference
into an example.
"""

import pytest
from tests.conftest import answer_of

from continuous_learning.core.storage import write_json
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.boxes.boxes import BoxInput
from continuous_learning.labeling.classes.filters import derive_support
from continuous_learning.labeling.classes.label_index import LabelEntry
from continuous_learning.labeling.classes.summaries import ClassImport, ObjectImport
from continuous_learning.labeling.labels import Labels
from continuous_learning.projects.classes import Classes
from continuous_learning.projects.image_records import ImageRecord
from continuous_learning.projects.projects import Projects

IMAGES = ["a" * 16, "b" * 16, "c" * 16]


@pytest.fixture
def setup(tmp_path):
    with Workspace.open(tmp_path / "ws") as workspace:
        projects = Projects(workspace)
        project = projects.create("P")
        classes = Classes(projects)
        classes.add(project.id, "A")
        classes.add(project.id, "B")
        records = {
            item: ImageRecord(item, f"{item}.jpg", (), ".jpg", "x", 1, 1, 1, "2026-01-01", "g")
            for item in IMAGES
        }
        write_json(
            projects.path_of(project.id) / "images.json",
            {"format_version": 1, "images": {key: record.to_json() for key, record in records.items()}},
        )
        yield Labels(projects, Images(projects)), project.id


def test_a_reference_is_never_part_of_the_support(setup):
    labels, pid = setup
    for image, class_id in zip(IMAGES, ("c001", "c002", "c001"), strict=True):
        labels.import_references(pid, [ClassImport(image, class_id)], "measure_all")
    assert labels.support(pid) == {}
    assert labels.support(pid, include_batch_accepted=True) == {}
    assert labels.summary(pid).labeled == 0 and labels.labeled_ids(pid, "classification") == set()
    assert all(labels.get(pid, image).state == "unlabeled" for image in IMAGES)


def test_the_support_derivation_reads_only_the_class_of_an_entry():
    entries = [
        LabelEntry(IMAGES[0], 0, None, None, 0, "c001", False),
        LabelEntry(IMAGES[1], 1, "c002", "human", 0, "c001", True),
    ]
    assert derive_support(entries) == {IMAGES[1]: "c002"}


def test_a_person_who_labels_a_reference_image_teaches_with_their_own_class(setup):
    labels, pid = setup
    labels.import_references(pid, [ClassImport(IMAGES[0], "c001")], "measure_all")
    labels.set_class(pid, IMAGES[0], "c002", 0)
    assert labels.support(pid) == {IMAGES[0]: "c002"}


def test_only_an_explicit_promotion_makes_a_reference_teach(setup):
    labels, pid = setup
    labels.import_references(pid, [ClassImport(IMAGES[0], "c001")], "measure_all")
    assert labels.support(pid) == {}
    labels.promote_reference(pid, [IMAGES[0]])
    assert labels.support(pid) == {IMAGES[0]: "c001"}
    assert labels.get(pid, IMAGES[0]).reference is None


@pytest.fixture
def boxes(tmp_path):
    with Workspace.open(tmp_path / "ws") as workspace:
        projects = Projects(workspace)
        project = projects.create("P", types=["detection"])
        Classes(projects).add(project.id, "Crack", annotation_type="detection")
        records = {
            item: ImageRecord(item, f"{item}.jpg", (), ".jpg", "x", 1, 100, 100, "2026-01-01", "g")
            for item in IMAGES
        }
        write_json(
            projects.path_of(project.id) / "images.json",
            {"format_version": 1, "images": {key: record.to_json() for key, record in records.items()}},
        )
        yield Labels(projects, Images(projects)), project.id


def test_reference_boxes_are_never_part_of_the_dataset_view_or_the_label(boxes):
    labels, pid = boxes
    sample = [BoxInput(None, "c001", [0.1, 0.1, 0.5, 0.5])]
    for image in IMAGES:
        answer_of(
            labels.import_box_reference_batch(pid, [ObjectImport(image, tuple(sample), True)], "measure_all")
        )
    assert labels.box_dataset(pid) == [] and labels.box_dataset(pid, include_batch_accepted=True) == []
    summary = labels.summary(pid, annotation_type="detection")
    assert summary.labeled == 0 and summary.boxes_per_class == {"c001": 0} and summary.complete == 0
    assert summary.reference.total == len(IMAGES)
    for image in IMAGES:
        record = labels.get(pid, image, annotation_type="detection")
        assert (record.state, record.objects, record.complete, record.rev) == ("unlabeled", (), False, 0)
    assert labels.labeled_ids(pid, "detection") == set()


def test_promoted_reference_boxes_are_examples_only_after_the_explicit_action(boxes):
    labels, pid = boxes
    sample = [BoxInput(None, "c001", [0.1, 0.1, 0.5, 0.5])]
    answer_of(
        labels.import_box_reference_batch(pid, [ObjectImport(IMAGES[0], tuple(sample), True)], "measure_all")
    )
    assert labels.box_dataset(pid) == []
    labels.promote_reference(pid, [IMAGES[0]], annotation_type="detection")
    assert [item["image_id"] for item in labels.box_dataset(pid)] == [IMAGES[0]]
    assert labels.summary(pid, annotation_type="detection").reference.total == 0
