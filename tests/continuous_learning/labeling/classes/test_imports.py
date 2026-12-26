"""Tests of labeling.classes.imports."""

import json

import pytest

from continuous_learning.core.errors_data import ImageNotFound
from continuous_learning.core.errors_labels import InvalidRequest
from continuous_learning.core.errors_ml import SuggestionChanged
from continuous_learning.core.errors_projects import ClassNotFound, TypeNotFound
from continuous_learning.core.storage import write_json
from continuous_learning.labeling.classes.constants import (
    CONFIRMED,
)
from continuous_learning.labeling.classes.review import ReviewOp
from continuous_learning.labeling.classes.summaries import ClassImport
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
    replaced = labels.import_classes(pid, [ClassImport(ids[0], "c002")], True)[ids[0]]
    assert (replaced.outcome, replaced.previous) == ("replaced", "c001")
    item = labels.get(pid, ids[0]).class_label
    assert (item.class_id, item.source, item.via) == ("c002", "human", "import")
    with pytest.raises(ClassNotFound):
        labels.import_classes(pid, [ClassImport(ids[1], "c099")], False)
    with pytest.raises(ImageNotFound):
        labels.import_classes(pid, [ClassImport(image_id(99), "c001")], False)


def reference_file(labels, pid, image):
    return json.loads(labels.path_of(pid, image).read_text(encoding="utf-8"))


def test_a_reference_is_kept_apart_and_the_image_stays_unlabeled(labels, pid, ids):
    result = labels.import_references(pid, [ClassImport(ids[0], "c002")], "measure_some")[ids[0]]
    assert result.outcome == "set"
    record = labels.get(pid, ids[0])
    assert (record.state, record.rev, record.image_classes) == ("unlabeled", 0, ())
    assert record.reference.class_id == "c002" and record.reference.via == "measure_some"
    data = reference_file(labels, pid, ids[0])
    assert data["format_version"] == 2 and data["image_classes"] == []
    assert data["reference"].keys() == {"class", "source", "at", "via"}
    assert data["reference"]["source"] == "import"
    assert labels.support(pid) == {}
    assert (
        labels.import_references(pid, [ClassImport(ids[0], "c002")], "measure_some")[ids[0]].outcome == "same"
    )
    assert (
        labels.import_references(pid, [ClassImport(ids[0], "c001")], "measure_all")[ids[0]].outcome
        == "replaced"
    )
    assert labels.get(pid, ids[0]).reference.class_id == "c001"


def test_an_image_taught_by_an_import_gets_no_reference(labels, pid, ids):
    labels.import_classes(pid, [ClassImport(ids[0], "c001")], False)
    assert (
        labels.import_references(pid, [ClassImport(ids[0], "c001")], "measure_all")[ids[0]].outcome == "same"
    )
    assert labels.get(pid, ids[0]).reference is None
    labels.import_references(pid, [ClassImport(ids[1], "c001")], "measure_some")
    labels.import_classes(
        pid, [ClassImport(ids[1], "c001")], False
    )  # teaching with the own label of the dataset moves it
    record = labels.get(pid, ids[1])
    assert record.reference is None and record.class_label.via == "import"


def test_an_image_kept_to_measure_with_another_class_is_a_conflict_and_never_an_example(labels, pid, ids):
    labels.import_references(pid, [ClassImport(ids[0], "c001")], "measure_some")
    kept = labels.import_classes(pid, [ClassImport(ids[0], "c002")], False)[ids[0]]
    assert (kept.outcome, kept.previous) == ("kept", "c001")
    record = labels.get(pid, ids[0])
    assert record.class_label is None and record.reference.class_id == "c001"
    replaced = labels.import_classes(pid, [ClassImport(ids[0], "c002")], True)[ids[0]]
    assert (replaced.outcome, replaced.previous) == ("replaced", "c001")
    record = labels.get(pid, ids[0])
    assert record.class_label is None and record.reference.class_id == "c002"


def test_promoting_moves_the_reference_into_the_label_and_refuses_the_rest(labels, pid, ids):
    labels.import_references(pid, [ClassImport(ids[0], "c002")], "measure_all")
    labels.import_references(pid, [ClassImport(ids[1], "c001")], "measure_all")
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
    labels.import_references(pid, [ClassImport(ids[0], "c001")], "measure_all")
    labels.suggest_many(pid, [(ids[0], {**guess("c002", model=2), "run": "j0007"})])
    with pytest.raises(SuggestionChanged) as raised:
        labels.review(pid, ids[0], 0, [ReviewOp("s1", "accept")], run="j0001")
    assert raised.value.params["suggestion"] is None and labels.get(pid, ids[0]).rev == 0


@pytest.fixture
def several(projects, classes):
    """A project whose images can have several classes: Sky, Tree and Car."""
    created = projects.create("Scenes", multi_label=True)
    for name in ("Sky", "Tree", "Car"):
        classes.add(created.id, name)
    fake_images(projects, created.id, 3)
    return created.id


def test_an_imported_set_teaches_every_class_and_an_empty_one_is_none_of_these(labels, several):
    first, second = image_id(1), image_id(2)
    assert (
        labels.import_classes(several, [ClassImport(first, "", ("c001", "c002", "c001"))], False)[
            first
        ].outcome
        == "set"
    )
    record = labels.get(several, first)
    got = [(item.class_id, item.via) for item in record.image_classes]
    assert got == [("c001", "import"), ("c002", "import")]
    assert (
        labels.import_classes(several, [ClassImport(first, "", ("c001", "c002"))], False)[first].outcome
        == "same"
    )
    kept = labels.import_classes(several, [ClassImport(first, "", ("c003",))], False)[first]
    assert (kept.outcome, kept.previous) == ("kept", "c001")
    assert (
        labels.import_classes(several, [ClassImport(first, "", ("c003",))], True)[first].outcome == "replaced"
    )
    assert [item.class_id for item in labels.get(several, first).image_classes] == ["c003"]
    labels.import_classes(several, [ClassImport(second, "", ())], False)
    none = labels.get(several, second)
    assert none.image_classes == () and none.complete is True
    with pytest.raises(ClassNotFound):
        labels.import_classes(several, [ClassImport(second, "", ("c099",))], True)


def test_an_imported_set_kept_to_measure_leaves_the_image_unlabeled(labels, several):
    first = image_id(1)
    kept = labels.import_references(several, [ClassImport(first, "", ("c002", "c003"))], "measure_all")[first]
    assert kept.outcome == "set"
    record = labels.get(several, first)
    assert record.image_classes == () and record.reference.image_classes == ("c002", "c003")
    again = labels.import_references(several, [ClassImport(first, "", ("c002", "c003"))], "measure_all")[
        first
    ]
    assert again.outcome == "same"
    assert (
        labels.import_references(several, [ClassImport(first, "", ())], "measure_all")[first].outcome
        == "replaced"
    )
    assert labels.get(several, first).reference.image_classes == ()


def test_a_set_is_refused_in_a_project_with_one_class_per_image(labels, pid, ids):
    with pytest.raises(InvalidRequest):
        labels.import_classes(pid, [ClassImport(ids[0], "", ("c001",))], False)
    with pytest.raises(InvalidRequest):
        labels.import_references(pid, [ClassImport(ids[0], "", ("c001",))], "measure_all")


def test_a_batch_of_imported_classes_answers_each_image_and_writes_only_the_changes(labels, pid, ids):
    labels.set_class(pid, ids[0], "c001", 0, CONFIRMED)
    labels.import_classes(pid, [ClassImport(ids[1], "c002")], False)
    wanted = [ClassImport(ids[0], "c002"), ClassImport(ids[1], "c002"), ClassImport(ids[2], "c001")]
    answers = labels.import_classes(pid, wanted, False)
    assert {key: (item.outcome, item.previous) for key, item in answers.items()} == {
        ids[0]: ("kept", "c001"),
        ids[1]: ("same", "c002"),
        ids[2]: ("set", None),
    }
    assert [labels.get(pid, image).class_label.class_id for image in ids[:3]] == ["c001", "c002", "c001"]
    kept = labels.import_references(
        pid, [ClassImport(ids[3], "c002"), ClassImport(ids[2], "c001")], "measure_all"
    )
    assert {key: item.outcome for key, item in kept.items()} == {ids[3]: "set", ids[2]: "same"}
    assert labels.get(pid, ids[3]).reference.class_id == "c002" and labels.get(pid, ids[2]).reference is None


def test_a_batch_with_a_missing_image_or_class_raises_after_writing_the_others(labels, pid, ids):
    with pytest.raises(ImageNotFound):
        labels.import_classes(pid, [ClassImport(ids[0], "c001"), ClassImport(image_id(99), "c001")], False)
    assert labels.get(pid, ids[0]).class_label.class_id == "c001"
    with pytest.raises(ClassNotFound):
        labels.import_references(pid, [ClassImport(ids[1], "c099")], "measure_all")
    assert labels.import_classes(pid, [], False) == {}
