"""Tests of labeling.classes.answers."""

import pytest
from tests.conftest import answer_of
from tests.continuous_learning.labeling.conftest import (
    block_mask,
    box,
    box_answer,
    fake_images,
    guess,
    mask_files_of,
    mask_guess,
    suggest_for_review,
)

from continuous_learning.core.errors_labels import InvalidRequest, LabelConflict
from continuous_learning.core.errors_ml import NoSuggestion, NothingToUndo, SuggestionChanged
from continuous_learning.core.errors_projects import ClassNotFound, TypeNotFound
from continuous_learning.labeling.classes.constants import ACCEPTED_BATCH, CONFIRMED, CORRECTED
from continuous_learning.labeling.classes.review import ReviewOp
from continuous_learning.labeling.classes.summaries import ObjectImport
from continuous_learning.labeling.shapes.geometry import polygon_to_mask
from continuous_learning.labeling.shapes.shapes import POLYGON, ShapeInput, polygon_of


def test_an_answer_to_a_suggestion_a_newer_run_replaced_writes_nothing(labels, pid, ids):
    labels.suggest_many(pid, [(ids[0], {**guess("c002", "likely", model=2), "run": "j0007"})])
    with pytest.raises(SuggestionChanged) as raised:
        labels.review(pid, ids[0], 0, [ReviewOp("s1", "accept")], run="j0001")
    assert raised.value.code == "suggestion_changed"
    assert raised.value.params["model"] == 2 and raised.value.params["run"] == "j0007"
    assert raised.value.params["suggestion"] == {
        "class": "c002",
        "level": "likely",
        "model": 2,
        "run": "j0007",
    }
    record = labels.get(pid, ids[0])
    assert (record.rev, record.class_label, record.suggestions[0]["run"]) == (0, None, "j0007")
    with pytest.raises(SuggestionChanged):
        labels.review(pid, ids[0], 0, [ReviewOp("s1", "reject")], run="j0001")
    accepted = labels.review(pid, ids[0], 0, [ReviewOp("s1", "accept")], run="j0007")
    assert accepted.class_label.origin["run"] == "j0007"
    labels.suggest_many(pid, [(ids[1], guess("c001"))])
    assert (
        labels.review(pid, ids[1], 0, [ReviewOp("s1", "accept")]).class_label is not None
    )  # no run: no check


def test_one_class_of_a_multi_label_suggestion_is_rejected_and_undo_gives_the_set_back(
    projects, classes, labels
):
    pid = projects.create("Scenes", multi_label=True).id
    for name in ("Sky", "Tree", "Car"):
        classes.add(pid, name)
    first = fake_images(projects, pid, 1)[0]
    top = [{"class": "c001", "score": 0.9}, {"class": "c002", "score": 0.8}, {"class": "c003", "score": 0.1}]
    sets = [{"class": "c001", "score": 0.9}, {"class": "c002", "score": 0.8}]
    labels.suggest_many(pid, [(first, {**guess("c001"), "top": top, "classes": sets})])
    with pytest.raises(InvalidRequest):
        labels.review(pid, first, 0, [ReviewOp("s1", "reject", "c003")])  # not in the suggested set
    rejected = labels.review(pid, first, 0, [ReviewOp("s1", "reject", "c002")])
    shown = rejected.suggestions[0]
    assert [item["class"] for item in shown["classes"]] == ["c001"]
    assert (shown["class"], shown["level"], shown["rejected"]) == ("c001", "uncertain", ["c002"])
    assert rejected.rejected_suggestions[0]["class"] == "c002" and rejected.class_label is None
    assert labels._index(pid).entries[first].rejected == ("c002",)
    undone = labels.undo_review(pid, first, rejected.rev)
    back = undone.suggestions[0]
    assert (back["class"], back["level"], len(back["classes"]), undone.rejected_suggestions) == (
        "c001",
        "likely",
        2,
        (),
    )


def test_accepting_a_multi_label_suggestion_gives_every_class_of_its_set_and_undo_takes_them_all(
    projects, classes, labels
):
    pid = projects.create("Scenes", multi_label=True).id
    for name in ("Sky", "Tree", "Car"):
        classes.add(pid, name)
    first, second = fake_images(projects, pid, 2)
    sets = [{"class": "c001", "score": 0.9}, {"class": "c002", "score": 0.8}]
    for image in (first, second):
        labels.suggest_many(pid, [(image, {**guess("c001"), "classes": sets})])
    batch = labels.review(pid, first, 0, [ReviewOp("s1", "accept")], batch=True)
    assert [(item.class_id, item.source) for item in batch.image_classes] == [
        ("c001", ACCEPTED_BATCH),
        ("c002", ACCEPTED_BATCH),
    ]
    assert all(item.origin["class"] == "c001" for item in batch.image_classes)
    one = labels.review(pid, second, 0, [ReviewOp("s1", "accept")])
    assert [(item.class_id, item.source) for item in one.image_classes] == [
        ("c001", CONFIRMED),
        ("c002", CONFIRMED),
    ]
    undone = labels.undo_review(pid, first, batch.rev)
    assert undone.image_classes == () and [item["class"] for item in undone.history] == ["c001", "c002"]


def test_accepting_a_suggested_none_of_these_labels_the_image_with_no_class_and_undo_takes_it_back(
    projects, classes, labels
):
    pid = projects.create("Scenes", multi_label=True).id
    for name in ("Sky", "Tree"):
        classes.add(pid, name)
    (first,) = fake_images(projects, pid, 1)
    labels.suggest_many(pid, [(first, {**guess("c001"), "classes": []})])
    accepted = labels.review(pid, first, 0, [ReviewOp("s1", "accept")])
    assert (accepted.image_classes, accepted.complete, accepted.state) == ((), True, "labeled")
    origin = {"model": 1, "run": "j0001", "level": "likely", "class": "c001"}
    assert accepted.none_answer == {"source": CONFIRMED, "from": origin}
    assert labels.reviewed_origins(pid, "classification") == [(CONFIRMED, origin)]
    undone = labels.undo_review(pid, first, accepted.rev)
    assert (undone.image_classes, undone.complete, undone.state) == ((), False, "unlabeled")
    assert (undone.none_answer, labels.reviewed_origins(pid, "classification")) == (None, [])


def test_rejecting_a_suggested_none_of_these_rejects_no_class_and_undo_gives_it_back(
    projects, classes, labels
):
    pid = projects.create("Scenes", multi_label=True).id
    for name in ("Sky", "Tree"):
        classes.add(pid, name)
    (first,) = fake_images(projects, pid, 1)
    labels.suggest_many(pid, [(first, {**guess("c001"), "classes": []})])
    rejected = labels.review(pid, first, 0, [ReviewOp("s1", "reject")])
    assert rejected.suggestions == () and len(rejected.rejected_suggestions) == 1
    assert labels._index(pid).entries[first].rejected == ()
    with pytest.raises(NothingToUndo):
        labels.forget_rejection(pid, first, rejected.rev, "c001")  # it rejects no class
    undone = labels.undo_review(pid, first, rejected.rev)
    assert (undone.suggestions[0]["class"], undone.suggestions[0]["classes"]) == ("c001", [])
    assert undone.rejected_suggestions == ()
    again = labels.review(pid, first, undone.rev, [ReviewOp("s1", "reject")])
    forgot = labels.forget_rejection(pid, first, again.rev, None)  # Info > Forget on "None of these"
    back = labels.forget_rejection(pid, first, forgot.rev, None, restore=True)
    assert (
        "forgotten_at" in forgot.rejected_suggestions[0]
        and "forgotten_at" not in back.rejected_suggestions[0]
    )
    labels.suggest_many(pid, [(first, {**guess("c001"), "classes": [{"class": "c001", "score": 0.9}]})])
    offered = labels.get(pid, first).suggestions[0]  # the next learning still offers the class
    assert (offered["class"], offered["level"], "rejected" in offered) == ("c001", "likely", False)


def test_rejecting_a_whole_multi_label_suggestion_rejects_each_class_and_undo_gives_it_back(
    projects, classes, labels
):
    pid = projects.create("Scenes", multi_label=True).id
    for name in ("Sky", "Tree", "Car"):
        classes.add(pid, name)
    first, second = fake_images(projects, pid, 2)
    sets = [{"class": "c001", "score": 0.9}, {"class": "c002", "score": 0.8}]
    for image in (first, second):
        labels.suggest_many(pid, [(image, {**guess("c001"), "classes": sets})])
    rejected = labels.review(pid, first, 0, [ReviewOp("s1", "reject")])
    assert rejected.suggestions == () and rejected.class_label is None
    assert [item["class"] for item in rejected.rejected_suggestions] == ["c001", "c002"]
    assert labels._index(pid).entries[first].rejected == ("c001", "c002")
    undone = labels.undo_review(pid, first, rejected.rev)
    back = undone.suggestions[0]
    assert (back["class"], len(back["classes"]), undone.rejected_suggestions) == ("c001", 2, ())
    other = labels.review(pid, second, 0, [ReviewOp("s1", "reject")])
    labels.forget_rejection(pid, second, other.rev, "c002")  # Info > Forget, one class at a time
    assert labels._index(pid).entries[second].rejected == ("c001",)


def test_a_class_is_rejected_alone_only_with_several_classes_per_image(labels, pid, ids):
    labels.suggest_many(pid, [(ids[0], guess("c002"))])
    with pytest.raises(InvalidRequest):
        labels.review(pid, ids[0], 0, [ReviewOp("s1", "reject", "c002")])


def test_the_index_keeps_the_rejected_classes_until_undo_or_the_label_takes_one(labels, pid, ids):
    labels.suggest_many(pid, [(ids[0], guess("c002"))])
    rejected = labels.review(pid, ids[0], 0, [ReviewOp("s1", "reject")])
    entry = labels._index(pid).entries[ids[0]]
    assert entry.rejected == ("c002",)
    undone = labels.undo_review(pid, ids[0], rejected.rev)
    assert labels._index(pid).entries[ids[0]].rejected == ()
    labels.suggest_many(pid, [(ids[0], guess("c002"))])
    again = labels.review(pid, ids[0], undone.rev, [ReviewOp("s1", "reject")])
    labels.set_class(
        pid, ids[0], "c002", again.rev
    )  # the person chose it after all: the rejection is dropped
    assert labels._index(pid).entries[ids[0]].rejected == ()


def test_a_new_guess_skips_the_rejected_class_until_it_is_forgotten(labels, pid, ids):
    top = [{"class": "c002", "score": 0.9}, {"class": "c001", "score": 0.5}]
    labels.suggest_many(pid, [(ids[0], {**guess("c002"), "top": top})])
    rejected = labels.review(pid, ids[0], 0, [ReviewOp("s1", "reject")])
    labels.suggest_many(pid, [(ids[0], {**guess("c002", model=2), "top": top})])
    shown = labels.get(pid, ids[0]).suggestions[0]
    assert (shown["class"], shown["level"], shown["rejected"], shown["model"]) == (
        "c001",
        "uncertain",
        ["c002"],
        2,
    )
    forgotten = labels.forget_rejection(pid, ids[0], rejected.rev, "c002")
    assert forgotten.rejected_suggestions[0]["forgotten_at"] and forgotten.updated["via"] == "forget"
    assert labels._index(pid).entries[ids[0]].rejected == ()
    labels.suggest_many(pid, [(ids[0], {**guess("c002", model=3), "top": top})])
    assert labels.get(pid, ids[0]).suggestions[0]["class"] == "c002"  # offered again
    with pytest.raises(NothingToUndo):
        labels.forget_rejection(pid, ids[0], forgotten.rev, "c002")
    restored = labels.forget_rejection(pid, ids[0], forgotten.rev, "c002", restore=True)
    assert "forgotten_at" not in restored.rejected_suggestions[0]
    assert labels._index(pid).entries[ids[0]].rejected == ("c002",)
    with pytest.raises(NothingToUndo):
        labels.forget_rejection(pid, ids[1], 0, "c002")


def test_a_review_needs_a_live_suggestion_and_a_valid_answer(labels, pid, ids):
    with pytest.raises(NoSuggestion):
        labels.review(pid, ids[0], 0, [ReviewOp("s1", "accept")])
    labels.suggest_many(pid, [(ids[0], guess("c002")), (ids[1], guess("c001", "dont_know"))])
    with pytest.raises(NoSuggestion):
        labels.review(pid, ids[0], 0, [ReviewOp("s9", "accept")])
    with pytest.raises(NoSuggestion):  # Don't know: no class to accept
        labels.review(pid, ids[1], 0, [ReviewOp("s1", "accept")])
    with pytest.raises(NoSuggestion):
        labels.review(pid, ids[1], 0, [ReviewOp("s1", "correct", "c002")])
    with pytest.raises(NoSuggestion):  # Don't know: nothing was offered, so there is nothing to reject
        labels.review(pid, ids[1], 0, [ReviewOp("s1", "reject")])
    assert labels.get(pid, ids[1]).rejected_suggestions == ()
    for ops, batch in (
        ([], False),
        ([ReviewOp("s1", "accept"), ReviewOp("s1", "reject")], False),
        ([ReviewOp("s1", "maybe")], False),
        ([ReviewOp("s1", "reject")], True),
        ([ReviewOp("s1", "correct")], False),
    ):
        with pytest.raises(InvalidRequest):
            labels.review(pid, ids[0], 0, ops, batch=batch)
    with pytest.raises(ClassNotFound):
        labels.review(pid, ids[0], 0, [ReviewOp("s1", "correct", "c099")])
    with pytest.raises(LabelConflict):
        labels.review(pid, ids[0], 4, [ReviewOp("s1", "accept")])
    labels.set_class(pid, ids[0], "c001", 0)
    with pytest.raises(NoSuggestion):  # a person labelled it: the guess is not live any more
        labels.review(pid, ids[0], 1, [ReviewOp("s1", "accept")])


def test_undo_makes_the_image_pending_again(labels, pid, ids):
    labels.suggest_many(pid, [(ids[0], guess("c002")), (ids[1], guess("c001", "uncertain"))])
    accepted = labels.review(pid, ids[0], 0, [ReviewOp("s1", "accept")])
    undone = labels.undo_review(pid, ids[0], accepted.rev)
    assert undone.class_label is None and undone.rev == 2 and undone.updated["via"] == "undo"
    assert undone.suggestions[0]["class"] == "c002"
    assert undone.history[-1]["source"] == CONFIRMED and undone.history[-1]["replaced_via"] == "undo"
    rejected = labels.review(pid, ids[1], 0, [ReviewOp("s1", "reject")])
    back = labels.undo_review(pid, ids[1], rejected.rev)
    assert back.rejected_suggestions == () and back.suggestions[0]["class"] == "c001"
    assert "rejected_at" not in back.suggestions[0]
    assert labels.review_summary(pid).to_review == 2
    with pytest.raises(NothingToUndo):  # the last write is the undo itself
        labels.undo_review(pid, ids[1], back.rev)
    plain = labels.set_class(pid, ids[2], "c001", 0)
    with pytest.raises(NothingToUndo):  # a plain label is not a review
        labels.undo_review(pid, ids[2], plain.rev)
    with pytest.raises(LabelConflict):
        labels.undo_review(pid, ids[0], 0)


def test_a_named_answer_is_undone_after_the_later_writes_of_the_image_were_undone(labels, pid, ids):
    labels.suggest_many(pid, [(ids[0], guess("c002"))])
    rejected = labels.review(pid, ids[0], 0, [ReviewOp("s1", "reject")])
    labelled = labels.set_class(pid, ids[0], "c001", rejected.rev)
    with pytest.raises(NothingToUndo):  # the class given after the reject is still there
        labels.undo_review(pid, ids[0], labelled.rev, answer="reject")
    cleared = labels.clear(pid, ids[0], labelled.rev)  # the undo of that class
    with pytest.raises(NothingToUndo):  # the last write is not the review
        labels.undo_review(pid, ids[0], cleared.rev)
    back = labels.undo_review(pid, ids[0], cleared.rev, answer="reject")
    assert back.rejected_suggestions == () and back.suggestions[0]["class"] == "c002"
    with pytest.raises(NothingToUndo):  # nothing was accepted
        labels.undo_review(pid, ids[0], back.rev, answer="accept")


def test_a_rejected_class_and_then_an_accepted_set_are_undone_one_after_the_other(projects, classes, labels):
    pid = projects.create("Scenes", multi_label=True).id
    for name in ("Sky", "Tree", "Car"):
        classes.add(pid, name)
    first = fake_images(projects, pid, 1)[0]
    sets = [{"class": "c001", "score": 0.9}, {"class": "c002", "score": 0.8}]
    labels.suggest_many(pid, [(first, {**guess("c001"), "classes": sets})])
    rejected = labels.review(pid, first, 0, [ReviewOp("s1", "reject", "c002")])
    accepted = labels.review(pid, first, rejected.rev, [ReviewOp("s1", "accept")])
    assert [item.class_id for item in accepted.image_classes] == ["c001"]
    undone = labels.undo_review(pid, first, accepted.rev, answer="accept")
    assert undone.image_classes == () and undone.suggestions[0]["rejected"] == ["c002"]
    back = labels.undo_review(pid, first, undone.rev, answer="reject")
    assert [item["class"] for item in back.suggestions[0]["classes"]] == ["c001", "c002"]
    assert back.rejected_suggestions == () and back.image_classes == ()


LIKELY_BOX = {"class": "c002", "bbox": [0.1, 0.1, 0.5, 0.5], "score": 0.9, "level": "likely"}

UNSURE_BOX = {"class": "c003", "bbox": [0.5, 0.5, 0.4, 0.4], "score": 0.4, "level": "uncertain"}


def test_accepting_a_check_takes_the_mark_off_and_undo_puts_it_back(labels, boxes_project):
    pid, ids = boxes_project
    labels.set_boxes(pid, ids[0], [], 0, absent=["c002", "c003"])
    labels.suggest_checks_many(pid, [(ids[0], box_answer(LIKELY_BOX))], annotation_type="detection")
    accepted = labels.review(pid, ids[0], 1, [ReviewOp("s1", "accept")], annotation_type="detection")
    assert accepted.absent == ("c003",) and [item["class"] for item in accepted.objects] == ["c002"]
    assert labels.review_summary(pid, annotation_type="detection").check == 0
    undone = labels.undo_review(pid, ids[0], accepted.rev, annotation_type="detection")
    assert set(undone.absent) == {"c002", "c003"} and undone.objects == ()
    assert undone.suggestions[0]["check"] is True


def test_a_suggested_box_is_accepted_rejected_and_undone_one_at_a_time(labels, boxes_project):
    pid, ids = boxes_project
    labels.suggest_boxes_many(pid, [(ids[0], box_answer(LIKELY_BOX, UNSURE_BOX))])
    accepted = labels.review(pid, ids[0], 0, [ReviewOp("s2", "accept")], annotation_type="detection")
    assert accepted.rev == 1 and accepted.state == "labeled"
    assert accepted.objects[0]["source"] == CONFIRMED and accepted.objects[0]["from"]["model"] == 2
    assert [item["id"] for item in accepted.suggestions] == ["s1"]
    rejected = labels.review(pid, ids[0], 1, [ReviewOp("s1", "reject")], annotation_type="detection")
    assert rejected.rejected_suggestions[0]["id"] == "s1" and rejected.suggestions == ()
    back = labels.undo_review(pid, ids[0], 2, annotation_type="detection")
    assert [item["id"] for item in back.suggestions] == ["s1"] and back.rev == 3
    corrected = labels.review(
        pid, ids[0], 3, [ReviewOp("s1", "correct", "c002")], annotation_type="detection"
    )
    assert corrected.objects[-1]["source"] == CORRECTED and corrected.objects[-1]["class"] == "c002"
    with pytest.raises(ClassNotFound):
        labels.review(pid, ids[0], 4, [ReviewOp("s1", "correct", "c001")], annotation_type="detection")
    with pytest.raises(LabelConflict):
        labels.review(pid, ids[0], 0, [ReviewOp("s1", "accept")], annotation_type="detection")
    undone = labels.undo_review(pid, ids[0], 4, annotation_type="detection")
    assert len(undone.objects) == 1 and undone.updated["via"] == "undo"


def test_a_rejected_box_is_not_suggested_again_on_its_image_until_it_is_forgotten(labels, boxes_project):
    pid, ids = boxes_project
    labels.suggest_boxes_many(pid, [(ids[0], box_answer(LIKELY_BOX, UNSURE_BOX))])
    rejected = labels.review(pid, ids[0], 0, [ReviewOp("s2", "reject")], annotation_type="detection")
    assert rejected.objects == ()  # a rejection never becomes a label
    moved = {**LIKELY_BOX, "bbox": [0.12, 0.1, 0.5, 0.5]}  # the same object a little to the side
    other_class = {**LIKELY_BOX, "class": "c003"}
    labels.suggest_boxes_many(pid, [(ids[0], box_answer(moved, other_class, UNSURE_BOX, model=3, run="j10"))])
    again = labels.get(pid, ids[0], annotation_type="detection")
    assert sorted(item["class"] for item in again.suggestions) == ["c003", "c003"]
    with pytest.raises(TypeNotFound):
        labels.forget_rejection(pid, ids[0], again.rev, "c002", annotation_type="segmentation")
    forgotten = labels.forget_rejection(pid, ids[0], again.rev, "c002", annotation_type="detection")
    assert forgotten.rejected_suggestions[0]["forgotten_at"] is not None
    with pytest.raises(NothingToUndo):
        labels.forget_rejection(pid, ids[0], forgotten.rev, "c003", annotation_type="detection")
    labels.suggest_boxes_many(pid, [(ids[0], box_answer(moved, model=4, run="j11"))])
    back = labels.get(pid, ids[0], annotation_type="detection").suggestions
    assert [item["class"] for item in back] == ["c002"]


def test_accepting_a_box_takes_the_image_out_of_the_measure_and_rejecting_does_not(labels, boxes_project):
    pid, ids = boxes_project
    for image_id in ids[:2]:
        answer_of(
            labels.import_box_reference_batch(
                pid, [ObjectImport(image_id, (box("c002", [0.1, 0.1, 0.5, 0.5]),), True)], "measure_all"
            )
        )
        labels.suggest_boxes_many(pid, [(image_id, box_answer(LIKELY_BOX))])
    kept = labels.review(pid, ids[0], 0, [ReviewOp("s1", "reject")], annotation_type="detection")
    assert kept.reference is not None and kept.reference.seen_at is None
    seen = labels.review(pid, ids[1], 0, [ReviewOp("s1", "accept")], annotation_type="detection")
    assert seen.reference is not None and seen.reference.seen_at is not None


def test_the_origins_of_one_by_one_answers_are_listed_and_batch_accepts_and_boxes_are_not(labels, pid, ids):
    labels.suggest_many(
        pid, [(ids[0], guess("c002", "uncertain", model=3)), (ids[1], guess("c001", model=3))]
    )
    labels.suggest_many(pid, [(ids[2], guess("c001", model=4)), (ids[3], guess("c001", model=4))])
    labels.review(pid, ids[0], 0, [ReviewOp("s1", "accept")])
    labels.review(pid, ids[1], 0, [ReviewOp("s1", "correct", "c002")])
    labels.review(pid, ids[2], 0, [ReviewOp("s1", "accept")], batch=True)
    found = labels.reviewed_origins(pid, "classification")
    assert sorted((source, origin["model"]) for source, origin in found) == [
        ("confirmed", 3),
        ("corrected", 3),
    ]


SEGMENTATION = "segmentation"


def test_accepting_a_suggested_mask_adds_a_confirmed_object_with_its_origin(labels, shapes_project):
    pid, ids = shapes_project
    shown = suggest_for_review(labels, pid, ids[0])
    ops = [ReviewOp("s2", "accept")]
    saved = labels.review(pid, ids[0], shown.rev, ops, annotation_type=SEGMENTATION, run="j1")
    (made,) = saved.objects
    assert (made["kind"], made["class"], made["source"]) == ("polygon", "c002", CONFIRMED)
    assert made["from"]["suggestion"] == "s2" and made["from"]["level"] == "likely"
    assert made["from"]["png"] == shown.suggestions[1]["png"]  # kept for Undo
    assert (polygon_to_mask(polygon_of(made), 40, 30) == block_mask(0, 0, 10, 10)).all()
    assert [item["id"] for item in saved.suggestions] == ["s1"]
    assert (saved.rev, saved.updated["via"]) == (1, "accept")


def test_correcting_a_mask_with_another_class_or_edited_pixels_is_corrected(labels, shapes_project):
    pid, ids = shapes_project
    shown = suggest_for_review(labels, pid, ids[0])
    edited = block_mask(15, 15, 22, 30)
    first = labels.review(
        pid,
        ids[0],
        shown.rev,
        [ReviewOp("s1", "correct", "c004", mask=edited)],
        annotation_type=SEGMENTATION,
    )
    (made,) = first.objects
    assert (made["class"], made["source"]) == ("c004", CORRECTED)
    assert (polygon_to_mask(polygon_of(made), 40, 30) == edited).all()
    second = labels.review(
        pid, ids[0], first.rev, [ReviewOp("s2", "correct", "c004")], annotation_type=SEGMENTATION
    )
    assert [item["source"] for item in second.objects] == [CORRECTED, CORRECTED]
    with pytest.raises(NoSuggestion):
        labels.review(pid, ids[0], second.rev, [ReviewOp("s2", "reject")], annotation_type=SEGMENTATION)


def test_rejecting_keeps_the_suggestion_and_undo_gives_it_back(labels, shapes_project):
    pid, ids = shapes_project
    shown = suggest_for_review(labels, pid, ids[0])
    rejected = labels.review(pid, ids[0], shown.rev, [ReviewOp("s1", "reject")], annotation_type=SEGMENTATION)
    assert rejected.objects == () and [item["id"] for item in rejected.suggestions] == ["s2"]
    (kept,) = rejected.rejected_suggestions
    assert kept["id"] == "s1" and "rejected_at" in kept
    assert len(mask_files_of(labels, pid, ids[0])) == 2  # the pixels of the rejection stay
    undone = labels.undo_review(pid, ids[0], rejected.rev, annotation_type=SEGMENTATION)
    assert [item["id"] for item in undone.suggestions] == ["s1", "s2"]
    assert undone.rejected_suggestions == () and undone.updated["via"] == "undo"
    with pytest.raises(NothingToUndo):
        labels.undo_review(pid, ids[0], undone.rev, annotation_type=SEGMENTATION)


def test_a_rejected_mask_is_not_suggested_again_until_forgotten(labels, shapes_project):
    pid, ids = shapes_project
    shown = suggest_for_review(labels, pid, ids[0])
    rejected = labels.review(pid, ids[0], shown.rev, [ReviewOp("s1", "reject")], annotation_type=SEGMENTATION)
    again = [mask_guess("c003", block_mask(15, 15, 25, 36), 0.9, "likely")]
    labels.suggest_masks_many(pid, [(ids[0], again, 3, "j2")], kind="mask", annotation_type=SEGMENTATION)
    assert labels.get(pid, ids[0], annotation_type=SEGMENTATION).suggestions == ()
    forgotten = labels.forget_rejection(pid, ids[0], rejected.rev, "c003", annotation_type=SEGMENTATION)
    assert forgotten.rejected_suggestions[0]["forgotten_at"] is not None
    labels.suggest_masks_many(pid, [(ids[0], again, 3, "j2")], kind="mask", annotation_type=SEGMENTATION)
    assert len(labels.get(pid, ids[0], annotation_type=SEGMENTATION).suggestions) == 1
    with pytest.raises(NothingToUndo):
        labels.forget_rejection(pid, ids[0], forgotten.rev, "c002", annotation_type=SEGMENTATION)


def test_undo_of_an_edited_answer_gives_the_suggestion_back_as_the_model_made_it(labels, shapes_project):
    pid, ids = shapes_project
    shown = suggest_for_review(labels, pid, ids[0])
    edited = labels.review(
        pid,
        ids[0],
        shown.rev,
        [ReviewOp("s1", "correct", mask=block_mask(0, 0, 8, 8))],
        annotation_type=SEGMENTATION,
    )
    assert len(mask_files_of(labels, pid, ids[0])) == 2  # the original of s1 stays for Undo
    undone = labels.undo_review(pid, ids[0], edited.rev, annotation_type=SEGMENTATION)
    assert undone.objects == ()
    assert [item["png"] for item in undone.suggestions] == [item["png"] for item in shown.suggestions]
    assert len(mask_files_of(labels, pid, ids[0])) == 2
    pixels = labels._mask_pixels(pid, ids[0], undone.suggestions[0], 40, 30)
    assert (pixels == block_mask(15, 15, 25, 35)).all()


def test_a_region_is_accepted_as_one_polygon_per_connected_part(labels, shapes_project):
    pid, ids = shapes_project
    shown = suggest_for_review(labels, pid, ids[0], kind="region")
    saved = labels.review(
        pid, ids[0], shown.rev, [ReviewOp("s1", "accept")], batch=True, annotation_type=SEGMENTATION
    )
    assert [(item["kind"], item["class"], item["source"], item["via"]) for item in saved.objects] == [
        ("polygon", "c002", ACCEPTED_BATCH, "batch")
    ] * 2
    assert saved.suggestions == ()
    covered = labels.regions(pid, ids[0], annotation_type=SEGMENTATION)
    assert covered == {"c002": pytest.approx(shown.suggestions[0]["area"])}
    undone = labels.undo_review(pid, ids[0], saved.rev, annotation_type=SEGMENTATION)
    assert undone.objects == () and undone.suggestions[0]["kind"] == "region"
    assert undone.suggestions[0]["png"] == shown.suggestions[0]["png"]


def test_one_write_answers_several_suggestions_and_one_undo_takes_them_back(labels, shapes_project):
    pid, ids = shapes_project
    shown = suggest_for_review(labels, pid, ids[0])
    ops = [ReviewOp("s1", "accept"), ReviewOp("s2", "accept")]
    saved = labels.review(pid, ids[0], shown.rev, ops, batch=True, annotation_type=SEGMENTATION)
    assert (saved.rev, len(saved.objects), saved.suggestions) == (shown.rev + 1, 2, ())
    assert saved.updated["suggestions"] == ["s1", "s2"]
    undone = labels.undo_review(pid, ids[0], saved.rev, annotation_type=SEGMENTATION)
    assert (undone.objects, [item["id"] for item in undone.suggestions]) == ((), ["s1", "s2"])
    twice = [ReviewOp("s1", "accept"), ReviewOp("s1", "accept")]
    with pytest.raises(InvalidRequest):
        labels.review(pid, ids[0], undone.rev, twice, annotation_type=SEGMENTATION)
    mixed = [ReviewOp("s1", "accept"), ReviewOp("s2", "reject")]
    with pytest.raises(InvalidRequest):
        labels.review(pid, ids[0], undone.rev, mixed, annotation_type=SEGMENTATION)


def test_undo_needs_a_review_as_the_last_write(labels, shapes_project):
    pid, ids = shapes_project
    shown = suggest_for_review(labels, pid, ids[0])
    saved = labels.review(pid, ids[0], shown.rev, [ReviewOp("s2", "accept")], annotation_type=SEGMENTATION)
    kept = [ShapeInput(item["id"], item["class"], POLYGON, item["points"]) for item in saved.objects]
    drawn = labels.set_shapes(pid, ids[0], kept, saved.rev, annotation_type=SEGMENTATION, complete=True)
    with pytest.raises(NothingToUndo):
        labels.undo_review(pid, ids[0], drawn.rev, annotation_type=SEGMENTATION)
    with pytest.raises(LabelConflict):
        labels.undo_review(pid, ids[0], saved.rev, annotation_type=SEGMENTATION)


def test_an_unknown_annotation_type_is_not_found_before_its_kind_is_checked(labels, pid, ids):
    with pytest.raises(TypeNotFound):
        labels.review(pid, ids[0], 0, [ReviewOp("s1", "accept")], annotation_type="nothing")
    with pytest.raises(TypeNotFound):
        labels.undo_review(pid, ids[0], 0, annotation_type="nothing")
    with pytest.raises(TypeNotFound):
        labels.forget_rejection(pid, ids[0], 0, "c001", annotation_type="nothing")
