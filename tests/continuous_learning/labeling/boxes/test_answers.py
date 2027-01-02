"""Tests of labeling.boxes.answers."""

import pytest
from tests.continuous_learning.labeling.conftest import box, box_answer

from continuous_learning.core.errors_labels import BoxDegenerate, BoxInvalid, BoxOutside
from continuous_learning.core.errors_ml import SuggestionChanged
from continuous_learning.core.errors_projects import ClassNotFound, TypeNotAvailable
from continuous_learning.labeling.classes.review import ReviewOp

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


def test_the_same_answer_again_is_not_a_new_suggestion_because_of_its_track(labels, boxes_project):
    pid, ids = boxes_project
    labels.suggest_boxes_many(pid, [(ids[0], box_answer(LIKELY_BOX))])
    current = labels.get(pid, ids[0], annotation_type="detection")
    linked = tuple({**item, "track": 4} for item in current.suggestions)
    labels._put_suggestions(pid, labels._read(pid, ids[0]), current, linked, "detection")
    assert labels.suggest_boxes_many(pid, [(ids[0], box_answer(LIKELY_BOX))]) == 0
    assert labels.get(pid, ids[0], annotation_type="detection").suggestions[0]["track"] == 4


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


def test_each_answer_is_checked_against_the_run_of_its_own_box(labels, boxes_project):
    pid, ids = boxes_project
    labels.suggest_boxes_many(pid, [(image_id, box_answer(LIKELY_BOX, run="j9")) for image_id in ids[:2]])
    text = {"boxes": [{**UNSURE_BOX, "prompt": {"text": "a dent"}}], "model": None, "run": "j10"}
    labels.add_text_boxes_many(pid, [(ids[0], text)])
    ops = [ReviewOp("s2", "accept", run="j10"), ReviewOp("s1", "accept", run="j9")]
    answered = labels.review(pid, ids[0], 0, ops, annotation_type="detection", run="j9")
    assert answered.suggestions == () and len(answered.objects) == 2
    with pytest.raises(SuggestionChanged):
        stale = [ReviewOp("s1", "accept", run="j1")]
        labels.review(pid, ids[1], 0, stale, annotation_type="detection", run="j9")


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


def test_boxes_found_from_a_text_are_stored_without_a_version(labels, boxes_project):
    pid, ids = boxes_project
    prompt = {"component": "owlv2", "variant": "base", "text": "a dent"}
    answer = {"boxes": [{**UNSURE_BOX, "prompt": prompt}], "model": None, "run": "j9"}
    assert labels.suggest_boxes_many(pid, [(ids[0], answer)]) == 1
    (stored,) = labels.get(pid, ids[0], annotation_type="detection").suggestions
    assert stored["model"] is None and stored["prompt"] == prompt and stored["run"] == "j9"


def test_boxes_from_a_text_join_the_suggestions_and_no_box_leaves_the_image_as_it_was(labels, boxes_project):
    pid, ids = boxes_project
    labels.suggest_boxes_many(pid, [(image_id, box_answer(LIKELY_BOX)) for image_id in ids[:2]])
    prompt = {"component": "owlv2", "variant": "base", "text": "a dent"}
    text = {"boxes": [{**UNSURE_BOX, "prompt": prompt}], "model": None, "run": "j10"}
    nothing = {"boxes": [], "model": None, "run": "j10"}
    assert labels.add_text_boxes_many(pid, [(ids[0], text), (ids[1], nothing)]) == 1
    first = labels.get(pid, ids[0], annotation_type="detection").suggestions
    assert [(item["id"], item["model"]) for item in first] == [("s2", None), ("s1", 2)]
    assert [item["id"] for item in labels.get(pid, ids[1], annotation_type="detection").suggestions] == ["s1"]


def test_a_version_suggesting_again_keeps_the_pending_boxes_from_a_text(labels, boxes_project):
    pid, ids = boxes_project
    labels.suggest_boxes_many(pid, [(ids[0], box_answer(LIKELY_BOX))])
    prompt = {"component": "owlv2", "variant": "base", "text": "a dent"}
    text = {"boxes": [{**UNSURE_BOX, "prompt": prompt}], "model": None, "run": "j10"}
    labels.add_text_boxes_many(pid, [(ids[0], text)])
    assert labels.suggest_boxes_many(pid, [(ids[0], box_answer(UNSURE_BOX))]) == 1
    after = labels.get(pid, ids[0], annotation_type="detection").suggestions
    assert [(item["id"], item["model"], item.get("prompt")) for item in after] == [
        ("s2", None, prompt),
        ("s1", 2, None),
    ]
    assert labels.suggest_boxes_many(pid, [(ids[0], box_answer(UNSURE_BOX))]) == 0  # the same
