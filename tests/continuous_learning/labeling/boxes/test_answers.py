"""Tests of labeling.boxes.answers."""

import pytest

from continuous_learning.core.errors_labels import BoxDegenerate, BoxInvalid, BoxOutside
from continuous_learning.core.errors_ml import SuggestionChanged
from continuous_learning.core.errors_projects import ClassNotFound, TypeNotAvailable
from continuous_learning.core.storage import write_json
from continuous_learning.labeling.boxes.boxes import BoxInput
from continuous_learning.labeling.classes.constants import HUMAN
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


@pytest.fixture
def boxes_project(projects, classes):
    """A project with classification (A) and detection (Scratch, Void) and four images of 4 x 3 px."""
    project = projects.create("Boxes", types=["classification", "detection"])
    classes.add(project.id, "A")
    classes.add(project.id, "Scratch", annotation_type="detection")
    classes.add(project.id, "Void", annotation_type="detection")
    return project.id, fake_images(projects, project.id, 4)


def box(class_id, bbox, box_id=None, source=HUMAN):
    return BoxInput(box_id, class_id, bbox, source)


def box_answer(*boxes, model=2, run="j9"):
    return {"boxes": [dict(item) for item in boxes], "model": model, "run": run}


LIKELY_BOX = {"class": "c002", "bbox": [0.1, 0.1, 0.5, 0.5], "score": 0.9, "level": "likely"}


UNSURE_BOX = {"class": "c003", "bbox": [0.5, 0.5, 0.4, 0.4], "score": 0.4, "level": "uncertain"}


def test_box_suggestions_go_only_to_images_nobody_labelled_and_never_change_rev(labels, boxes_project):
    pid, ids = boxes_project
    labels.set_boxes(pid, ids[1], [box("c002", [0.1, 0.1, 0.5, 0.5])], 0)
    answers = [
        (ids[0], box_answer(LIKELY_BOX, UNSURE_BOX)),
        (ids[1], box_answer(LIKELY_BOX)),
        ("ffffffffffffffff", box_answer(LIKELY_BOX)),
        (ids[2], box_answer()),
    ]
    assert labels.suggest_boxes_many(pid, answers) == 1  # ids[2]: no box and nothing before, nothing to write
    first = labels.get(pid, ids[0], annotation_type="detection")
    assert first.rev == 0 and first.objects == ()
    assert [(item["id"], item["kind"], item["level"]) for item in first.suggestions] == [
        ("s1", "box", "uncertain"),
        ("s2", "box", "likely"),
    ]
    assert labels.get(pid, ids[1], annotation_type="detection").suggestions == ()
    assert labels.suggest_boxes_many(pid, [(ids[0], box_answer(LIKELY_BOX, UNSURE_BOX))]) == 0  # the same
    with pytest.raises(ClassNotFound):
        labels.suggest_boxes_many(pid, [(ids[0], box_answer({**LIKELY_BOX, "class": "c001"}))])
    with pytest.raises(TypeNotAvailable):
        labels.suggest_boxes_many(pid, [], annotation_type="classification")


def test_a_rejected_check_keeps_the_label_and_the_same_version_does_not_flag_it_again(labels, boxes_project):
    pid, ids = boxes_project
    labels.set_boxes(pid, ids[0], [], 0, complete=True)
    labels.suggest_checks_many(pid, [(ids[0], box_answer(LIKELY_BOX))], annotation_type="detection")
    rejected = labels.review(pid, ids[0], 1, [ReviewOp("s1", "reject")], annotation_type="detection")
    assert rejected.complete is True and rejected.objects == () and rejected.suggestions == ()
    moved = {**LIKELY_BOX, "bbox": [0.0, 0.6, 0.3, 0.3]}  # another box, so not a repeat of the rejection
    assert labels.suggest_checks_many(pid, [(ids[0], box_answer(moved))], annotation_type="detection") == 0
    newer = box_answer(moved, model=3, run="j10")
    assert labels.suggest_checks_many(pid, [(ids[0], newer)], annotation_type="detection") == 1


def test_the_stale_answer_to_a_suggested_box_names_the_suggestion_that_replaced_it(labels, boxes_project):
    pid, ids = boxes_project
    labels.suggest_boxes_many(pid, [(ids[0], box_answer(LIKELY_BOX, model=3, run="j9"))])
    with pytest.raises(SuggestionChanged) as raised:
        labels.review(pid, ids[0], 0, [ReviewOp("s1", "accept")], annotation_type="detection", run="j1")
    assert raised.value.params["suggestion"] == {
        "class": "c002",
        "level": "likely",
        "model": 3,
        "run": "j9",
    }


def test_a_moved_box_is_checked_and_clamped_like_a_drawn_box_before_it_is_written(labels, boxes_project):
    pid, ids = boxes_project
    labels.suggest_boxes_many(pid, [(ids[0], box_answer(LIKELY_BOX))])
    refused = (
        ((0.1, 0.1, 1e-7, 0.3), BoxDegenerate),
        ((1.2, 0.1, 0.2, 0.2), BoxOutside),
        ((0.1, 0.1, float("nan"), 0.2), BoxInvalid),
    )
    for bbox, error in refused:
        with pytest.raises(error):
            labels.review(pid, ids[0], 0, [ReviewOp("s1", "accept", None, bbox)], annotation_type="detection")
    assert labels.get(pid, ids[0], annotation_type="detection").rev == 0
    moved = labels.review(
        pid, ids[0], 0, [ReviewOp("s1", "accept", None, (0.5, 0.4, 0.9, 0.9))], annotation_type="detection"
    )
    assert moved.objects[-1]["bbox"] == [0.5, 0.4, 0.5, 0.6]
