"""Tests of detection.state."""

import json
from functools import partial

from continuous_learning.labeling.classes.label_index import LabelEntry
from continuous_learning.ml.catalog.families import Families
from continuous_learning.ml.core import review_counts
from continuous_learning.ml.detection import choice as detect_choice
from continuous_learning.ml.detection import detect
from continuous_learning.ml.detection import state as detect_state
from continuous_learning.ml.detection.box_predictions import (
    PredictedBox,
)
from continuous_learning.ml.versions.models import list_cards

WAIT = 60


def test_to_check_lists_the_images_marked_as_having_no_object_only():
    entries = {
        "a": LabelEntry("a", 1, None, None, complete=True),
        "b": LabelEntry("b", 1, None, None, absent=("c001",)),
        "c": LabelEntry("c", 1, None, None, 1, boxes=(("c001", 1),), complete=True),
        "d": LabelEntry("d", 1, None, None, 1, boxes=(("c001", 1),), absent=("c002",)),
        "e": None,
    }
    assert detect.to_check(entries) == ["a", "b"]
    answers = {"a": {"boxes": [{"class": "c002"}]}, "b": {"boxes": [{"class": "c002"}]}}
    assert detect_state.found_checks(answers, entries) == 1


def test_answers_keep_the_threshold_and_the_level():
    choice = detect.DetectChoice(
        Families().get("fake-detect"), {"id": "mean"}, "cpu", {"score_threshold": 0.5}
    )
    boxes = {
        "a": [PredictedBox("c1", (0.1, 0.1, 0.2, 0.2), 0.9), PredictedBox("c1", (0.6, 0.6, 0.2, 0.2), 0.4)]
    }
    answers = detect.answers_from(boxes, choice, 0.8, 3, "j1")
    assert answers == {
        "a": {
            "boxes": [{"class": "c1", "bbox": [0.1, 0.1, 0.2, 0.2], "score": 0.9, "level": "likely"}],
            "model": 3,
            "run": "j1",
        }
    }
    assert choice.nms_iou == 0.5
    assert review_counts.level_counts(answers, {}, "boxes") == {"likely": 1, "uncertain": 0}
    kept = LabelEntry("a", 0, None, None, reference="box_reference")
    assert review_counts.level_counts(answers, {"a": kept}, "boxes") == {"likely": 0, "uncertain": 0}
    assert (
        review_counts.reviewable_images(answers, {}, "boxes") == 1
        and review_counts.reviewable_images(answers, {"a": kept}, "boxes") == 0
    )


def test_answers_leave_out_an_uncertain_part_of_a_better_box_of_its_class():
    choice = detect.DetectChoice(
        Families().get("fake-detect"), {"id": "mean"}, "cpu", {"score_threshold": 0.3}
    )
    person = PredictedBox("c1", (0.2, 0.1, 0.3, 0.8), 0.7)
    legs = PredictedBox("c1", (0.22, 0.5, 0.26, 0.38), 0.4)
    answers = detect.answers_from({"a": [person, legs]}, choice, 0.8, 3, "j1")
    assert [item["bbox"] for item in answers["a"]["boxes"]] == [[0.2, 0.1, 0.3, 0.8]]
    assert review_counts.level_counts(answers, {}, "boxes") == {"likely": 0, "uncertain": 1}


def test_an_image_labelled_in_another_type_is_still_to_suggest_for_the_boxes(kit):
    """The labels of two types are separate: a class of images (Normal, Defect...) never answers for boxes."""
    unlabelled = kit.add_images(3)
    other = kit.classes.add(kit.pid, "Defect", annotation_type="classification").id
    for image_id in unlabelled[:2]:
        kit.labels.set_class(kit.pid, image_id, other, 0, annotation_type="classification")
    entries = detect.open_entries(kit.labels, kit.pid, "detection")
    assert sorted(detect.to_suggest(entries)) == sorted(unlabelled)
    assert detect.to_check(entries) == []


def test_the_learn_state_of_boxes_counts_boxes_per_class_and_the_images_since_the_last_version(kit):
    empty = detect_state.box_learn_state(kit.images, kit.labels, kit.pid, "detection")
    assert (empty.unit, empty.support, empty.can_learn, empty.latest) == ("boxes", 0, False, None)
    assert (
        empty.per_class == dict.fromkeys(kit.class_ids, 0) and empty.min_classes == detect_choice.MIN_CLASSES
    )
    kit.populate(teach=3, references=4, unlabelled=0)
    (one,) = kit.add_images(1)
    kit.labels.set_boxes(kit.pid, one, kit.boxes(0, 0), 0, complete=True)
    state = detect_state.box_learn_state(kit.images, kit.labels, kit.pid, "detection")
    assert state.per_class == {kit.class_ids[0]: 5, kit.class_ids[1]: 3}  # reference boxes never count
    assert (state.support, state.classes_ready, state.can_learn) == (4, 2, True)
    view = kit.labels.box_dataset(kit.pid)  # the index counts what the dataset view reads from the files
    assert len(view) == state.support and sum(len(line["objects"]) for line in view) == 8
    assert kit.scheduler.wait(kit.train().id, WAIT).state == "done"
    (two,) = kit.add_images(1)
    kit.labels.set_boxes(kit.pid, two, kit.boxes(1), 0, complete=True)
    after = detect_state.box_learn_state(kit.images, kit.labels, kit.pid, "detection")
    assert (after.latest, after.new_since_last) == (1, 1)


def support_as_drawn(original, folder, name, classes, images, project_id, ids):
    """Stand in for ``detect.predicted``: the held-out support boxes are the boxes the person drew."""
    if name != detect.SUPPORT_FILE:
        return original(folder, name, classes, images, project_id, ids)
    text = (folder.parent / detect.VIEW_FILE).read_text(encoding="utf-8")
    lines = [json.loads(row) for row in text.splitlines() if row.strip()]
    return {
        line["image_id"]: [PredictedBox(item["class"], tuple(item["bbox"]), 0.99) for item in line["objects"]]
        for line in lines
    }


def test_the_held_out_support_boxes_calibrate_the_levels_with_the_validation(kit, monkeypatch):
    kit.populate(teach=30, references=4, unlabelled=2)
    monkeypatch.setattr(detect, "predicted", partial(support_as_drawn, detect.predicted))
    done = kit.scheduler.wait(kit.train().id, WAIT)
    assert done.state == "done", (done.error_code, done.error_params)
    levels = list_cards(kit.project_dir)[0]["levels"]
    assert levels["likely"]["status"] == "calibrated" and levels["likely"]["answers"] >= 10
    assert "more_images" not in levels["likely"]
    assert levels["likely_from"] is not None and "leaving each image out" in levels["rule"]
