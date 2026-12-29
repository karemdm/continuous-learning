"""Tests of labeling.classes.suggestions."""

import pytest
from tests.continuous_learning.labeling.conftest import fake_images, guess, image_id

from continuous_learning.core.errors_data import ImageNotFound
from continuous_learning.core.errors_projects import ClassNotFound, TypeNotFound
from continuous_learning.labeling.classes.constants import ACCEPTED_BATCH, CONFIRMED, CORRECTED
from continuous_learning.labeling.classes.review import ReviewOp
from continuous_learning.labeling.classes.summaries import ClassImport


def test_suggestions_live_apart_and_change_neither_the_class_nor_the_revision(labels, pid, ids):
    labels.set_class(pid, ids[0], "c001", 0)
    guessed = labels.suggest(pid, ids[0], "c002", 0.7, 3, "r1")
    assert guessed.rev == 1 and guessed.class_label.class_id == "c001"
    assert guessed.suggestions[0]["class"] == "c002" and guessed.suggestions[0]["model"] == 3
    again = labels.suggest(pid, ids[0], "c001", 0.4, 4, "r2")
    assert len(again.suggestions) == 1 and again.suggestions[0]["run"] == "r2"
    kept = labels.set_class(pid, ids[0], "c002", 1)  # a person labels: the guess is still there
    assert kept.suggestions == again.suggestions
    only = labels.suggest(pid, ids[1], "c001", 0.5, 1, "r1")
    assert (only.rev, only.state) == (0, "unlabeled") and labels.summary(pid).labeled == 1
    with pytest.raises(ClassNotFound):
        labels.suggest(pid, ids[1], "c099", 0.5, 1, "r1")
    with pytest.raises(ImageNotFound):
        labels.suggest(pid, image_id(99), "c001", 0.5, 1, "r1")


def test_guesses_for_unknown_images_or_classes_are_refused_or_skipped(labels, pid, ids):
    assert labels.suggest_many(pid, [(image_id(99), guess("c001"))]) == 0
    with pytest.raises(ClassNotFound):
        labels.suggest_many(pid, [(ids[0], guess("c099"))])
    with pytest.raises(TypeNotFound):
        labels.suggest_many(pid, [(ids[0], guess("c001"))], annotation_type="nothing")
    with pytest.raises(TypeNotFound):
        labels.suggest_many(pid, [], annotation_type="nothing")
    nameless = {key: value for key, value in guess("c001").items() if key != "class"}
    with pytest.raises(ClassNotFound):
        labels.suggest_many(pid, [(ids[1], guess("c001")), (ids[0], nameless)])
    assert labels.get(pid, ids[1]).suggestions  # the image before the bad guess is written


def test_the_review_summary_counts_a_scope_and_its_buckets_add_up(labels, pid, ids):
    labels.set_class(pid, ids[0], "c001", 0)
    labels.suggest_many(pid, [(ids[1], guess("c001", "uncertain")), (ids[2], guess("c002", "dont_know"))])
    whole = labels.review_summary(pid)
    assert (whole.total, whole.labeled, whole.to_review, whole.to_label) == (6, 1, 2, 3)
    assert (whole.uncertain, whole.dont_know, whole.likely) == (1, 1, 0)
    scoped = labels.review_summary(pid, only=[ids[0], ids[1], image_id(99)])
    assert (scoped.total, scoped.labeled, scoped.to_review, scoped.to_label) == (2, 1, 1, 0)
    assert labels.review_summary(pid) is whole  # kept until the next write
    assert labels.review_summary(pid, include_reference=True) is not whole
    labels.set_class(pid, ids[3], "c001", 0)
    assert labels.review_summary(pid).labeled == 2
    with pytest.raises(TypeNotFound):
        labels.review_summary(pid, annotation_type="nothing")


def test_accepting_a_suggestion_copies_its_origin_and_leaves_the_review(labels, pid, ids):
    labels.suggest_many(pid, [(ids[0], guess("c002", "uncertain", model=3))])
    record = labels.review(pid, ids[0], 0, [ReviewOp("s1", "accept")])
    item = record.class_label
    assert (item.class_id, item.source, item.via) == ("c002", CONFIRMED, None)
    assert item.origin == {"model": 3, "run": "j0001", "level": "uncertain", "class": "c002"}
    assert record.updated["via"] == "accept" and record.rev == 1
    assert labels.get(pid, ids[0]).class_label.origin == item.origin  # stored as "from"
    assert labels.review_summary(pid).to_review == 0
    batch = labels.suggest_many(pid, [(ids[1], guess("c001"))])
    assert batch == 1
    batched = labels.review(pid, ids[1], 0, [ReviewOp("s1", "accept")], batch=True)
    assert (batched.class_label.source, batched.class_label.via) == (ACCEPTED_BATCH, "batch")


def anomaly_classes(projects, classes, pid):
    projects.add_type(pid, "anomaly")
    classes.add(pid, "Crack", annotation_type="anomaly")
    found = projects.get(pid).classes_of("anomaly")
    normal = next(item.id for item in found if item.reserved)
    return normal, [item.id for item in found if not item.reserved]


def side_guess(chosen, other, model):
    top = [{"class": chosen, "score": 0.8}, {"class": other, "score": 0.2}]
    return {**guess(chosen, model=model), "top": top}


def test_a_rejected_abnormal_is_suggested_normal_whatever_defect_class_comes_next(
    labels, projects, classes, pid, ids
):
    normal, (defect, crack) = anomaly_classes(projects, classes, pid)
    labels.suggest_many(pid, [(ids[0], side_guess(defect, normal, 1))], annotation_type="anomaly")
    rejected = labels.review(pid, ids[0], 0, [ReviewOp("s1", "reject")], annotation_type="anomaly")
    labels.suggest_many(pid, [(ids[0], side_guess(crack, normal, 2))], annotation_type="anomaly")
    shown = labels.get(pid, ids[0], annotation_type="anomaly").suggestions[0]
    assert (shown["class"], shown["level"], shown["rejected"]) == (normal, "uncertain", [crack])
    labels.forget_rejection(pid, ids[0], rejected.rev, defect, annotation_type="anomaly")
    labels.suggest_many(pid, [(ids[0], side_guess(crack, normal, 3))], annotation_type="anomaly")
    assert labels.get(pid, ids[0], annotation_type="anomaly").suggestions[0]["class"] == crack


def test_a_rejected_normal_is_suggested_abnormal_and_both_sides_rejected_is_dont_know(
    labels, projects, classes, pid, ids
):
    normal, (defect, _) = anomaly_classes(projects, classes, pid)
    labels.suggest_many(pid, [(ids[0], side_guess(normal, defect, 1))], annotation_type="anomaly")
    labels.review(pid, ids[0], 0, [ReviewOp("s1", "reject")], annotation_type="anomaly")
    labels.suggest_many(pid, [(ids[0], side_guess(normal, defect, 2))], annotation_type="anomaly")
    record = labels.get(pid, ids[0], annotation_type="anomaly")
    assert (record.suggestions[0]["class"], record.suggestions[0]["level"]) == (defect, "uncertain")
    labels.review(pid, ids[0], record.rev, [ReviewOp("s1", "reject")], annotation_type="anomaly")
    labels.suggest_many(pid, [(ids[0], side_guess(defect, normal, 3))], annotation_type="anomaly")
    shown = labels.get(pid, ids[0], annotation_type="anomaly").suggestions[0]
    assert (shown["class"], shown["level"]) == (None, "dont_know")
    assert labels.support(pid, annotation_type="anomaly") == {}  # a rejection is never an example


def test_correcting_and_rejecting_a_suggestion(labels, pid, ids):
    labels.suggest_many(pid, [(ids[0], guess("c002")), (ids[1], guess("c001", "uncertain"))])
    corrected = labels.review(pid, ids[0], 0, [ReviewOp("s1", "correct", "c001")])
    assert (corrected.class_label.class_id, corrected.class_label.source) == ("c001", CORRECTED)
    assert corrected.class_label.origin["class"] == "c002"
    rejected = labels.review(pid, ids[1], 0, [ReviewOp("s1", "reject")])
    assert rejected.suggestions == () and rejected.rejected_suggestions[0]["class"] == "c001"
    assert rejected.class_label is None and rejected.updated["via"] == "reject" and rejected.rev == 1
    counts = labels.review_summary(pid)
    assert (counts.to_review, counts.labeled, counts.to_label) == (0, 1, 5)  # a reject goes back to To label


def test_correcting_to_the_class_the_model_guessed_is_an_accept(labels, pid, ids):
    labels.suggest_many(pid, [(ids[0], guess("c002"))])
    record = labels.review(pid, ids[0], 0, [ReviewOp("s1", "correct", "c002")])
    assert record.image_classes[0].class_id == "c002" and record.image_classes[0].source == CONFIRMED


def test_reviewing_an_image_kept_to_measure_takes_it_out_and_undo_keeps_it_out(labels, pid, ids):
    labels.import_references(pid, [ClassImport(ids[0], "c001")], "measure_some")
    labels.suggest_many(pid, [(ids[0], guess("c001"))])
    accepted = labels.review(pid, ids[0], 0, [ReviewOp("s1", "accept")])
    assert accepted.reference.seen_at is not None
    undone = labels.undo_review(pid, ids[0], accepted.rev)
    assert undone.reference.seen_at is not None and undone.class_label is None
    assert labels.review_summary(pid).held_back == 0


def test_the_class_filter_never_reveals_the_class_of_an_image_kept_to_measure(labels, pid, ids):
    labels.import_references(pid, [ClassImport(ids[0], "c002")], "measure_some")
    labels.suggest_many(pid, [(ids[0], guess("c002", "likely")), (ids[1], guess("c002", "likely"))])
    for include in (False, True):
        total, page = labels.list_images(pid, "all", 0, 10, "c002", suggested=True, include_reference=include)
        assert [item.id for item, _ in page] == [ids[1]]
    assert labels.list_images(pid, "all", 0, 10, "c002", suggested=False, include_reference=True)[0] == 0
    counts = labels.review_summary(pid, include_reference=True, class_id="c002")
    assert (counts.total, counts.to_review, counts.held_back) == (1, 1, 0)


def test_the_summary_of_a_class_filter_is_of_the_filtered_scope(labels, pid, ids):
    labels.set_class(pid, ids[0], "c001", 0)
    labels.set_class(pid, ids[1], "c002", 0)
    labels.suggest_many(pid, [(ids[2], guess("c001", "likely")), (ids[3], guess("c002", "uncertain"))])
    whole = labels.review_summary(pid)
    assert (whole.total, whole.to_label, whole.to_review, whole.labeled) == (6, 2, 2, 2)
    one = labels.review_summary(pid, class_id="c001")
    assert (one.total, one.to_label, one.to_review, one.labeled, one.likely) == (2, 0, 1, 1, 1)
    both = labels.review_summary(pid, class_id=["c001", "c002"])
    assert both.total == 4 and both.labeled == labels.list_images(pid, "labeled", 0, 10, ["c001", "c002"])[0]
    assert both.to_review == labels.list_images(pid, "all", 0, 10, ["c001", "c002"], suggested=True)[0]
    assert labels.review_summary(pid, class_id="c099").total == 0


def test_the_pending_class_suggestions_are_those_of_the_images_nobody_labelled(labels, pid, ids):
    labels.suggest(pid, ids[0], "c001", 0.9, 1, "r1")
    labels.suggest(pid, ids[1], "c002", 0.8, 1, "r1")
    labels.set_class(pid, ids[1], "c001", 0)  # a person answered: it waits for no one
    found = labels.pending_class_suggestions(pid, "classification")
    assert [(image, [item["class"] for item in items]) for image, items in found] == [(ids[0], ["c001"])]
    assert labels.pending_class_suggestions(pid, "classification", only=[ids[1]]) == []


def test_a_rejected_none_of_these_is_not_suggested_again_until_forgotten(projects, classes, labels):
    pid = projects.create("Scenes", multi_label=True).id
    for name in ("Sky", "Tree"):
        classes.add(pid, name)
    (first,) = fake_images(projects, pid, 1)
    none = {**guess("c001"), "top": [{"class": "c001", "score": 0.4}], "classes": []}
    labels.suggest_many(pid, [(first, none)])
    rejected = labels.review(pid, first, 0, [ReviewOp("s1", "reject")])
    labels.suggest_many(pid, [(first, {**none, "model": 2})])
    shown = labels.get(pid, first).suggestions[0]
    assert (shown["classes"], shown["level"], shown["rejected_none"]) == (
        [{"class": "c001", "score": 0.8}],
        "uncertain",
        True,
    )
    labels.forget_rejection(pid, first, rejected.rev, None)
    labels.suggest_many(pid, [(first, {**none, "model": 3})])
    assert labels.get(pid, first).suggestions[0]["classes"] == []
