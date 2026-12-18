"""Tests of labeling.classes.moves."""

import pytest
from tests.continuous_learning.labeling.conftest import fake_images

from continuous_learning.core.errors_labels import InvalidRequest
from continuous_learning.core.errors_projects import ClassNotFound, TypeNotAvailable
from continuous_learning.labeling.boxes.boxes import BoxInput
from continuous_learning.labeling.classes.constants import CORRECTED, HUMAN


@pytest.fixture
def boxes(projects, classes):
    """A project with classification (A) and detection (Dog, Car, Cat) and three images."""
    project = projects.create("Street", types=["classification", "detection"])
    classes.add(project.id, "A")
    for name in ("Dog", "Car", "Cat"):
        classes.add(project.id, name, annotation_type="detection")
    ids = fake_images(projects, project.id, 3)
    found = [item.id for item in projects.get(project.id).classes_of("detection")]
    return project.id, ids, found


def test_the_boxes_of_a_class_take_the_other_class_and_nothing_else_changes(labels, boxes):
    pid, ids, (dog, car, cat) = boxes
    drawn = [BoxInput(None, dog, (0, 0, 0.5, 0.5), HUMAN), BoxInput(None, cat, (0.5, 0.5, 0.5, 0.5), HUMAN)]
    labels.set_boxes(pid, ids[0], drawn, 0, complete=True, annotation_type="detection")
    labels.set_boxes(
        pid,
        ids[1],
        [BoxInput(None, cat, (0.1, 0.1, 0.5, 0.5), HUMAN)],
        0,
        absent=[car],
        annotation_type="detection",
    )
    report = labels.move_objects(pid, [ids[0], ids[0], ids[1], ids[2]], dog, car, annotation_type="detection")
    assert (report.updated, report.failed, report.boxes) == ((ids[0],), (), 1)
    first = labels.get(pid, ids[0], annotation_type="detection")
    assert [item["class"] for item in first.objects] == [car, cat] and first.complete and first.rev == 2
    untouched = labels.get(pid, ids[1], annotation_type="detection")
    assert untouched.rev == 1 and untouched.absent == (car,)


def test_a_class_marked_absent_is_unmarked_when_boxes_move_into_it(labels, boxes):
    pid, ids, (dog, car, _) = boxes
    labels.set_boxes(
        pid,
        ids[0],
        [BoxInput(None, dog, (0, 0, 0.5, 0.5), HUMAN)],
        0,
        absent=[car],
        annotation_type="detection",
    )
    labels.move_objects(pid, [ids[0]], dog, car, annotation_type="detection")
    assert labels.get(pid, ids[0], annotation_type="detection").absent == ()


def test_an_accepted_suggestion_that_moves_becomes_corrected(labels, boxes):
    pid, ids, (dog, car, _) = boxes
    labels.set_boxes(
        pid, ids[0], [BoxInput(None, dog, (0, 0, 0.5, 0.5), "confirmed")], 0, annotation_type="detection"
    )
    labels.move_objects(pid, [ids[0]], dog, car, annotation_type="detection")
    assert labels.get(pid, ids[0], annotation_type="detection").objects[0]["source"] == CORRECTED


def test_a_move_checks_the_type_and_both_classes(labels, boxes):
    pid, ids, (dog, car, _) = boxes
    with pytest.raises(TypeNotAvailable):
        labels.move_objects(pid, ids, dog, car, annotation_type="classification")
    with pytest.raises(ClassNotFound):
        labels.move_objects(pid, ids, dog, "c999", annotation_type="detection")
    with pytest.raises(InvalidRequest):
        labels.move_objects(pid, ids, dog, dog, annotation_type="detection")
    report = labels.move_objects(pid, ["nope"], dog, car, annotation_type="detection")
    assert [item.code for item in report.failed] == ["image_not_found"]
