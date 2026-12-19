"""Tests of labeling.shapes.answers."""

import numpy as np
import pytest

from continuous_learning.core.errors_labels import InvalidRequest, MaskInvalid
from continuous_learning.core.errors_projects import ClassNotFound, TypeNotAvailable
from continuous_learning.core.storage import write_json
from continuous_learning.labeling.classes.review import ReviewOp
from continuous_learning.labeling.shapes.mask_review import MaskGuess
from continuous_learning.labeling.shapes.shapes import MASK, ShapeInput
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


@pytest.fixture
def shapes_project(projects, classes):
    """A project with classification (A) and segmentation (Cell, Dust, Stain, Rust), 40 x 30 px."""
    project = projects.create("Masks", types=["classification", SEGMENTATION])
    classes.add(project.id, "A")
    classes.add(project.id, "Cell", annotation_type=SEGMENTATION)
    classes.add(project.id, "Dust", annotation_type=SEGMENTATION)
    classes.add(project.id, "Stain", annotation_type=SEGMENTATION)
    classes.add(project.id, "Rust", annotation_type=SEGMENTATION)
    records = {
        image_id(n): ImageRecord(image_id(n), f"{n}.png", (), ".png", "x", 10, 40, 30, "2026-01-01", "g")
        for n in range(1, 5)
    }
    data = {"format_version": 1, "images": {key: item.to_json() for key, item in records.items()}}
    write_json(projects.path_of(project.id) / "images.json", data)
    return project.id, list(records)


SEGMENTATION = "segmentation"


def block_mask(top, left, bottom, right):
    pixels = np.zeros((30, 40), dtype=bool)
    pixels[top:bottom, left:right] = True
    return pixels


def mask_files_of(labels, pid, iid):
    folder = labels.projects.path_of(pid) / "masks" / iid
    return sorted(item.name for item in folder.iterdir()) if folder.is_dir() else []


def mask_guess(class_id, mask, score=0.5, level="uncertain"):
    return MaskGuess(class_id, mask, score, level)


def test_suggested_masks_are_stored_as_png_files_apart_from_the_label(labels, shapes_project):
    pid, ids = shapes_project
    folder = labels.projects.path_of(pid)
    first = [
        mask_guess("c002", block_mask(0, 0, 10, 10), 0.9, "likely"),
        mask_guess("c003", block_mask(5, 5, 20, 30)),
    ]
    written = labels.suggest_masks_many(
        pid,
        [(ids[0], first, 3, "j1"), ("unknown", first, 3, "j1")],
        kind="mask",
        annotation_type=SEGMENTATION,
    )
    assert written == 1
    record = labels.get(pid, ids[0], annotation_type=SEGMENTATION)
    assert [(item["id"], item["kind"], item["level"]) for item in record.suggestions] == [
        ("s1", "mask", "uncertain"),
        ("s2", "mask", "likely"),
    ]
    assert (record.rev, record.state, record.objects) == (0, "unlabeled", ())
    assert len(mask_files_of(labels, pid, ids[0])) == 2
    same = labels.suggest_masks_many(
        pid, [(ids[0], first, 3, "j1")], kind="mask", annotation_type=SEGMENTATION
    )
    assert same == 0  # nothing changed: no write
    second = [mask_guess("c002", block_mask(0, 0, 12, 12), 0.4)]
    labels.suggest_masks_many(pid, [(ids[0], second, 4, "j2")], kind="mask", annotation_type=SEGMENTATION)
    assert len(mask_files_of(labels, pid, ids[0])) == 3  # the backup of the label points at the old files
    labels.suggest_masks_many(pid, [(ids[0], first, 5, "j3")], kind="mask", annotation_type=SEGMENTATION)
    assert len(mask_files_of(labels, pid, ids[0])) == 3  # the files of the oldest suggestions went
    assert (folder / "masks" / ids[0]).is_dir()
    labels.set_shapes(
        pid,
        ids[1],
        [ShapeInput(None, "c002", MASK, mask=block_mask(0, 0, 4, 4))],
        0,
        annotation_type=SEGMENTATION,
    )
    skipped = labels.suggest_masks_many(
        pid, [(ids[1], second, 4, "j2")], kind="mask", annotation_type=SEGMENTATION
    )
    assert skipped == 0  # a labelled image never gets suggestions


def test_suggested_masks_check_the_kind_the_type_and_the_classes(labels, shapes_project, boxes_project):
    pid, ids = shapes_project
    guesses = [mask_guess("c002", block_mask(0, 0, 10, 10))]
    with pytest.raises(InvalidRequest):
        labels.suggest_masks_many(pid, [(ids[0], guesses, 1, "j")], kind="box", annotation_type=SEGMENTATION)
    with pytest.raises(TypeNotAvailable):
        labels.suggest_masks_many(pid, [], kind="mask", annotation_type="classification")
    with pytest.raises(ClassNotFound):
        labels.suggest_masks_many(
            pid,
            [(ids[0], [mask_guess("c999", block_mask(0, 0, 4, 4))], 1, "j")],
            kind="region",
            annotation_type=SEGMENTATION,
        )
    with pytest.raises(MaskInvalid):
        labels.suggest_masks_many(
            pid,
            [(ids[0], [mask_guess("c002", np.ones((40, 30), dtype=bool))], 1, "j")],
            kind="mask",
            annotation_type=SEGMENTATION,
        )


def flag(labels, pid, image, guesses, model=3, run="j1"):
    return labels.suggest_mask_checks_many(
        pid, [(image, guesses, model, run)], kind="mask", annotation_type=SEGMENTATION
    )


def test_a_mask_on_an_image_marked_empty_is_a_check_and_accepting_it_takes_the_mark_off(
    labels, shapes_project
):
    pid, ids = shapes_project
    labels.set_shapes(pid, ids[0], [], 0, annotation_type=SEGMENTATION, complete=True)
    found = [mask_guess("c002", block_mask(0, 0, 10, 10), 0.9, "likely")]
    assert flag(labels, pid, ids[0], found) == 1
    record = labels.get(pid, ids[0], annotation_type=SEGMENTATION)
    assert record.complete is True and record.objects == () and record.suggestions[0]["check"] is True
    assert len(mask_files_of(labels, pid, ids[0])) == 1
    accepted = labels.review(
        pid, ids[0], record.rev, [ReviewOp("s1", "accept")], annotation_type=SEGMENTATION
    )
    assert accepted.complete is False and accepted.objects[0]["class"] == "c002"
    undone = labels.undo_review(pid, ids[0], accepted.rev, annotation_type=SEGMENTATION)
    assert undone.complete is True and undone.objects == () and undone.suggestions[0]["check"] is True


def test_only_masks_of_a_class_marked_absent_are_checks_and_a_rejection_holds_for_the_version(
    labels, shapes_project
):
    pid, ids = shapes_project
    labels.set_shapes(pid, ids[0], [], 0, annotation_type=SEGMENTATION, absent=["c003"])
    found = [mask_guess("c002", block_mask(0, 0, 10, 10)), mask_guess("c003", block_mask(10, 10, 20, 30))]
    assert flag(labels, pid, ids[0], found) == 1
    record = labels.get(pid, ids[0], annotation_type=SEGMENTATION)
    assert [item["class"] for item in record.suggestions] == ["c003"]
    rejected = labels.review(
        pid, ids[0], record.rev, [ReviewOp("s1", "reject")], annotation_type=SEGMENTATION
    )
    assert rejected.absent == ("c003",) and rejected.suggestions == ()
    moved = [mask_guess("c003", block_mask(0, 20, 10, 40))]  # not a repeat of the rejection
    assert flag(labels, pid, ids[0], moved) == 0  # the same version does not flag it again
    assert flag(labels, pid, ids[0], moved, model=4, run="j2") == 1


def test_checks_leave_alone_an_image_with_shapes_no_mark_or_other_suggestions(labels, shapes_project):
    pid, ids = shapes_project
    found = [mask_guess("c002", block_mask(0, 0, 10, 10))]
    shape = [ShapeInput(None, "c002", MASK, mask=block_mask(0, 0, 4, 4))]
    labels.set_shapes(pid, ids[0], shape, 0, annotation_type=SEGMENTATION, complete=True)
    labels.suggest_masks_many(pid, [(ids[2], found, 3, "j1")], kind="mask", annotation_type=SEGMENTATION)
    assert flag(labels, pid, ids[0], found) == 0  # it has a shape
    assert flag(labels, pid, ids[1], found) == 0  # nobody marked it
    assert flag(labels, pid, ids[2], found) == 0  # it has suggestions to review
    labels.set_shapes(pid, ids[3], [], 0, annotation_type=SEGMENTATION, complete=True)
    assert flag(labels, pid, ids[3], found) == 1
    assert flag(labels, pid, ids[3], []) == 0  # nothing contradicts the mark any more: the check goes
    assert labels.get(pid, ids[3], annotation_type=SEGMENTATION).suggestions == ()
    with pytest.raises(InvalidRequest):
        labels.suggest_mask_checks_many(pid, [], kind="box", annotation_type=SEGMENTATION)
