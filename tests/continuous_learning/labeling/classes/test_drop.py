"""Tests of labeling.classes.drop."""

from functools import partial

import numpy as np
import pytest

from continuous_learning.core.errors_projects import TypeNotFound
from continuous_learning.core.storage import backup_of, write_json
from continuous_learning.labeling.classes.drop import (
    every_model,
    is_gone,
    is_model,
    of_class,
    of_models,
    of_unknown_class,
)
from continuous_learning.labeling.shapes.mask_review import MaskGuess
from continuous_learning.projects.image_records import ImageRecord
from continuous_learning.projects.project_models import DETECTION, SEGMENTATION


def guess(class_id, model):
    return {"class": class_id, "score": 0.9, "level": "likely", "model": model, "run": f"j{model}"}


def typed_project(projects, classes, annotation_type):
    """A project with one annotation type of objects, two classes and three images of 40 x 30 px."""
    project = projects.create("Objects", types=[annotation_type])
    classes.add(project.id, "Cell", annotation_type=annotation_type)
    classes.add(project.id, "Dust", annotation_type=annotation_type)
    records = {
        f"{n:016x}": ImageRecord(f"{n:016x}", f"{n}.png", (), ".png", "x", 10, 40, 30, "2026-01-01", "g")
        for n in range(1, 4)
    }
    data = {"format_version": 1, "images": {key: item.to_json() for key, item in records.items()}}
    write_json(projects.path_of(project.id) / "images.json", data)
    return project.id, list(records)


def test_the_model_tests_name_one_version_or_the_versions_that_are_gone():
    assert is_model(2, 2) and not is_model(2, 3) and not is_model(1, True) and not is_model(2, None)
    existing = frozenset({1, 3})
    assert [is_gone(existing, model) for model in (1, 2, 3, None, "m1")] == [False, True, False, True, True]
    assert every_model(1) and every_model(None)


def test_the_classes_suggested_by_a_version_go_and_the_labels_stay(labels, pid, ids):
    labels.suggest_many(
        pid,
        [(ids[0], guess("c001", 2)), (ids[1], guess("c002", 2)), (ids[2], guess("c002", 3))]
        + [(ids[3], guess("c001", 2))],
    )
    labels.set_class(pid, ids[3], "c001", 0)
    of_two = partial(is_model, 2)
    assert labels.suggested_by(pid, "classification", of_two) == [
        ids[0],
        ids[1],
    ]  # a labelled one waits for no answer
    before = labels.get(pid, ids[0]).rev
    assert labels.drop_suggestions(pid, "classification", of_two) == 3
    assert labels.get(pid, ids[3]).suggestions == ()
    assert labels.get(pid, ids[0]).suggestions == () and labels.get(pid, ids[0]).rev == before
    assert labels.get(pid, ids[2]).suggestions[0]["model"] == 3  # another version keeps its suggestion
    assert labels.get(pid, ids[3]).class_label.class_id == "c001"
    review = labels.review_summary(pid)
    assert (review.to_review, review.labeled) == (1, 1)
    assert labels.suggested_by(pid, "classification", of_two) == []
    assert labels.drop_suggestions(pid, "classification", of_two) == 0


def test_the_suggestions_of_versions_that_are_gone_are_dropped(labels, pid, ids):
    labels.suggest_many(pid, [(ids[0], guess("c001", 1)), (ids[1], guess("c002", 4))])
    gone = partial(is_gone, frozenset({4}))
    assert labels.drop_suggestions(pid, "classification", gone) == 1
    assert labels.get(pid, ids[0]).suggestions == () and labels.get(pid, ids[1]).suggestions != ()


def test_suggested_boxes_go_and_the_boxes_of_a_person_stay(labels, projects, classes):
    pid, ids = typed_project(projects, classes, DETECTION)
    box = {"class": "c001", "bbox": [0.1, 0.1, 0.2, 0.2], "score": 0.8, "level": "likely"}
    labels.suggest_boxes_many(
        pid,
        [
            (ids[0], {"boxes": [box], "model": 2, "run": "j2"}),
            (ids[1], {"boxes": [box], "model": 3, "run": "j3"}),
        ],
    )
    assert labels.drop_suggestions(pid, DETECTION, partial(is_model, 2)) == 1
    assert labels.get(pid, ids[0], annotation_type=DETECTION).suggestions == ()
    assert len(labels.get(pid, ids[1], annotation_type=DETECTION).suggestions) == 1
    with pytest.raises(TypeNotFound):
        labels.drop_suggestions(pid, "classification", partial(is_model, 2))


def test_suggested_masks_go_with_their_files(labels, projects, classes):
    pid, ids = typed_project(projects, classes, SEGMENTATION)
    pixels = np.zeros((30, 40), dtype=bool)
    pixels[2:12, 3:20] = True
    labels.suggest_masks_many(
        pid,
        [(ids[0], [MaskGuess("c001", pixels, 0.7, "likely")], 2, "j2")],
        kind="mask",
        annotation_type=SEGMENTATION,
    )
    folder = projects.path_of(pid) / "masks" / ids[0]
    assert folder.is_dir()
    assert labels.suggested_by(pid, SEGMENTATION, partial(is_model, 2)) == [ids[0]]
    assert labels.drop_suggestions(pid, SEGMENTATION, partial(is_model, 2)) == 1
    assert labels.get(pid, ids[0], annotation_type=SEGMENTATION).suggestions == ()
    kept = [item.name for item in folder.iterdir()]
    assert len(kept) == 1 and kept[0] in backup_of(labels.path_of(pid, ids[0])).read_text(encoding="utf-8")


def test_the_references_of_a_class_go_and_the_others_stay(labels, pid, ids):
    labels.import_reference(pid, ids[0], "c001", "measure_some")
    labels.import_reference(pid, ids[1], "c001", "measure_some")
    labels.import_reference(pid, ids[2], "c002", "measure_some")
    labels.set_class(pid, ids[1], "c002", 0)  # a person labelled it: it left the evaluation, the pair stays
    assert labels.drop_references(pid, "c001", "classification") == 2
    assert labels.get(pid, ids[0]).reference is None and labels.get(pid, ids[1]).reference is None
    assert labels.get(pid, ids[1]).class_label.class_id == "c002"
    assert labels.get(pid, ids[2]).reference.class_id == "c002"
    assert labels.summary(pid).reference.per_class == {"c001": 0, "c002": 1}
    assert labels.drop_references(pid, "c001", "classification") == 0


def test_the_suggestion_tests_read_the_version_or_the_class():
    assert of_models(partial(is_model, 2), {"model": 2}) and not of_models(partial(is_model, 2), {"model": 3})
    assert of_class("c001", {"class": "c001"})
    assert not of_class("c001", {"class": "c002"}) and not of_class("c001", {})
    known = frozenset({"c001"})
    assert of_unknown_class(known, {"class": "c002"})
    assert not of_unknown_class(known, {"class": "c001"}) and not of_unknown_class(known, {})


def test_a_deleted_class_takes_its_suggestions_and_references_back_to_label(labels, pid, ids):
    labels.suggest_many(pid, [(ids[0], guess("c001", 2)), (ids[1], guess("c002", 2))])
    labels.import_reference(pid, ids[2], "c001", "measure_some")
    assert labels.review_summary(pid).to_review == 2
    assert labels.drop_class(pid, "c001", "classification") == 2
    assert labels.get(pid, ids[0]).suggestions == () and labels.get(pid, ids[2]).reference is None
    assert labels.get(pid, ids[1]).suggestions[0]["class"] == "c002"  # another class keeps its suggestion
    assert labels.review_summary(pid).to_review == 1
    assert labels.drop_class(pid, "c001", "classification") == 0


def test_a_deleted_class_takes_its_suggested_boxes_and_the_other_boxes_stay(labels, projects, classes):
    pid, ids = typed_project(projects, classes, DETECTION)
    cell = {"class": "c001", "bbox": [0.1, 0.1, 0.2, 0.2], "score": 0.8, "level": "likely"}
    dust = {"class": "c002", "bbox": [0.5, 0.5, 0.2, 0.2], "score": 0.8, "level": "likely"}
    labels.suggest_boxes_many(pid, [(ids[0], {"boxes": [cell, dust], "model": 2, "run": "j2"})])
    assert labels.drop_class(pid, "c001", DETECTION) == 1
    left = labels.get(pid, ids[0], annotation_type=DETECTION).suggestions
    assert [item["class"] for item in left] == ["c002"]


def test_suggestions_of_a_class_deleted_without_them_are_cleared(labels, projects, classes, pid, ids):
    labels.suggest_many(pid, [(ids[0], guess("c001", 2)), (ids[1], guess("c002", 2))])
    classes.delete(pid, "c001")  # this store of classes leaves the suggestions behind
    assert labels.review_summary(pid).to_review == 2
    assert labels.drop_unknown_classes(projects.get(pid)) == 1
    assert labels.get(pid, ids[0]).suggestions == ()
    assert labels.get(pid, ids[1]).suggestions[0]["class"] == "c002"
    assert labels.review_summary(pid).to_review == 1
    assert labels.drop_unknown_classes(projects.get(pid)) == 0


def test_suggested_boxes_of_a_class_deleted_without_them_are_cleared(labels, projects, classes):
    pid, ids = typed_project(projects, classes, DETECTION)
    cell = {"class": "c001", "bbox": [0.1, 0.1, 0.2, 0.2], "score": 0.8, "level": "likely"}
    dust = {"class": "c002", "bbox": [0.5, 0.5, 0.2, 0.2], "score": 0.8, "level": "likely"}
    labels.suggest_boxes_many(pid, [(ids[0], {"boxes": [cell, dust], "model": 2, "run": "j2"})])
    classes.delete(pid, "c001", annotation_type=DETECTION)
    assert labels.drop_unknown_classes(projects.get(pid)) == 1
    left = labels.get(pid, ids[0], annotation_type=DETECTION).suggestions
    assert [item["class"] for item in left] == ["c002"]


def test_a_later_suggested_box_of_a_deleted_class_is_cleared(labels, projects, classes):
    pid, ids = typed_project(projects, classes, DETECTION)
    cell = {"class": "c001", "bbox": [0.1, 0.1, 0.2, 0.2], "score": 0.8, "level": "likely"}
    dust = {"class": "c002", "bbox": [0.5, 0.5, 0.2, 0.2], "score": 0.8, "level": "likely"}
    labels.suggest_boxes_many(pid, [(ids[0], {"boxes": [dust, cell], "model": 2, "run": "j2"})])
    classes.delete(pid, "c001", annotation_type=DETECTION)
    assert labels.drop_unknown_classes(projects.get(pid)) == 1
    left = labels.get(pid, ids[0], annotation_type=DETECTION).suggestions
    assert [item["class"] for item in left] == ["c002"]
