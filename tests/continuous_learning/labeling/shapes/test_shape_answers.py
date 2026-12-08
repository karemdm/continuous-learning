"""Tests of labeling.shapes.shape_answers."""

import numpy as np
import pytest

from continuous_learning.core.errors_labels import InvalidRequest
from continuous_learning.core.errors_projects import ClassNotFound, TypeNotAvailable
from continuous_learning.core.storage import write_json
from continuous_learning.data.media.image_records import ImageRecord
from continuous_learning.labeling.shapes.mask_review import MaskGuess
from continuous_learning.labeling.shapes.shapes import MASK, ShapeInput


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
    assert len(mask_files_of(labels, pid, ids[0])) == 1  # the files of the old suggestions went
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
