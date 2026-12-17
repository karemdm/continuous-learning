"""Tests of labeling.classes.imports."""

import json

import pytest

from continuous_learning.core.errors_data import ImageNotFound
from continuous_learning.core.errors_ml import SuggestionChanged
from continuous_learning.core.errors_projects import ClassNotFound, TypeNotFound
from continuous_learning.core.storage import write_json
from continuous_learning.labeling.classes.constants import (
    CONFIRMED,
)
from continuous_learning.labeling.classes.review import ReviewOp
from continuous_learning.projects.image_records import ImageRecord


def image_id(number):
    return f"{number:016x}"


def fake_images(projects, project_id, count):
    """Write an ``images.json`` of ``count`` images without any file (a label needs only the index)."""
    records = {
        image_id(n): ImageRecord(image_id(n), f"{n}.jpg", (), ".jpg", "x", 10, 4, 3, "2026-01-01", "g")
        for n in range(1, count + 1)
    }
    data = {"format_version": 1, "images": {key: item.to_json() for key, item in records.items()}}
    write_json(projects.path_of(project_id) / "images.json", data)
    return list(records)


def test_import_class_replaces_when_asked_and_checks_the_class_and_the_image(labels, pid, ids):
    labels.set_class(pid, ids[0], "c001", 0, CONFIRMED)
    replaced = labels.import_class(pid, ids[0], "c002", replace_existing=True)
    assert (replaced.outcome, replaced.previous) == ("replaced", "c001")
    item = labels.get(pid, ids[0]).class_label
    assert (item.class_id, item.source, item.via) == ("c002", "human", "import")
    with pytest.raises(ClassNotFound):
        labels.import_class(pid, ids[1], "c099", False)
    with pytest.raises(ImageNotFound):
        labels.import_class(pid, image_id(99), "c001", False)


def reference_file(labels, pid, image):
    return json.loads(labels.path_of(pid, image).read_text(encoding="utf-8"))


def test_a_reference_is_kept_apart_and_the_image_stays_unlabeled(labels, pid, ids):
    result = labels.import_reference(pid, ids[0], "c002", "measure_some")
    assert result.outcome == "set"
    record = labels.get(pid, ids[0])
    assert (record.state, record.rev, record.image_classes) == ("unlabeled", 0, ())
    assert record.reference.class_id == "c002" and record.reference.via == "measure_some"
    data = reference_file(labels, pid, ids[0])
    assert data["format_version"] == 2 and data["image_classes"] == []
    assert data["reference"].keys() == {"class", "source", "at", "via"}
    assert data["reference"]["source"] == "import"
    assert labels.support(pid) == {}
    assert labels.import_reference(pid, ids[0], "c002", "measure_some").outcome == "same"
    assert labels.import_reference(pid, ids[0], "c001", "measure_all").outcome == "replaced"
    assert labels.get(pid, ids[0]).reference.class_id == "c001"


def test_an_image_taught_by_an_import_gets_no_reference(labels, pid, ids):
    labels.import_class(pid, ids[0], "c001", False)
    assert labels.import_reference(pid, ids[0], "c001", "measure_all").outcome == "same"
    assert labels.get(pid, ids[0]).reference is None
    labels.import_reference(pid, ids[1], "c001", "measure_some")
    labels.import_class(pid, ids[1], "c001", False)  # teaching with the own label of the dataset moves it
    record = labels.get(pid, ids[1])
    assert record.reference is None and record.class_label.via == "import"


def test_an_image_kept_to_measure_with_another_class_is_a_conflict_and_never_an_example(labels, pid, ids):
    labels.import_reference(pid, ids[0], "c001", "measure_some")
    kept = labels.import_class(pid, ids[0], "c002", replace_existing=False)
    assert (kept.outcome, kept.previous) == ("kept", "c001")
    record = labels.get(pid, ids[0])
    assert record.class_label is None and record.reference.class_id == "c001"
    replaced = labels.import_class(pid, ids[0], "c002", replace_existing=True)
    assert (replaced.outcome, replaced.previous) == ("replaced", "c001")
    record = labels.get(pid, ids[0])
    assert record.class_label is None and record.reference.class_id == "c002"


def test_promoting_moves_the_reference_into_the_label_and_refuses_the_rest(labels, pid, ids):
    labels.import_reference(pid, ids[0], "c002", "measure_all")
    labels.import_reference(pid, ids[1], "c001", "measure_all")
    labels.set_class(pid, ids[1], "c002", 0)  # a person decided: promoting must not replace it
    report = labels.promote_reference(pid, [ids[0], ids[0], ids[1], ids[2]])
    assert report.updated == (ids[0],)
    assert [(item.image_id, item.code) for item in report.failed] == [
        (ids[1], "no_reference"),
        (ids[2], "no_reference"),
    ]
    record = labels.get(pid, ids[0])
    assert record.reference is None and record.rev == 1
    label = record.class_label
    assert (label.class_id, label.source, label.via) == ("c002", "human", "import")
    assert labels.get(pid, ids[1]).class_label.class_id == "c002"
    assert labels.summary(pid).reference.total == 0


def guess(class_id, level="likely", model=1):
    return {"class": class_id, "score": 0.8, "level": level, "margin": 0.3, "model": model, "run": "j0001"}


@pytest.fixture
def boxes_project(projects, classes):
    """A project with classification (A) and detection (Scratch, Void) and four images of 4 x 3 px."""
    project = projects.create("Boxes", types=["classification", "detection"])
    classes.add(project.id, "A")
    classes.add(project.id, "Scratch", annotation_type="detection")
    classes.add(project.id, "Void", annotation_type="detection")
    return project.id, fake_images(projects, project.id, 4)


def test_promoting_references_checks_the_type(labels, boxes_project):
    pid, ids = boxes_project
    with pytest.raises(TypeNotFound):
        labels.promote_reference(pid, ids, annotation_type="anomaly")


def test_a_changed_suggestion_of_an_image_kept_to_measure_is_not_given_back(labels, pid, ids):
    labels.import_reference(pid, ids[0], "c001", "measure_all")
    labels.suggest_many(pid, [(ids[0], {**guess("c002", model=2), "run": "j0007"})])
    with pytest.raises(SuggestionChanged) as raised:
        labels.review(pid, ids[0], 0, [ReviewOp("s1", "accept")], run="j0001")
    assert raised.value.params["suggestion"] is None and labels.get(pid, ids[0]).rev == 0
