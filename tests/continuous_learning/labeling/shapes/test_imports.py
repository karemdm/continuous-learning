"""Tests of labeling.shapes.imports."""

import numpy as np
import pytest

from continuous_learning.core.errors_data import ImageNotFound
from continuous_learning.core.errors_projects import ClassNotFound
from continuous_learning.core.storage import write_json
from continuous_learning.labeling.classes.summaries import ObjectImport, answer_of
from continuous_learning.labeling.shapes.shapes import MASK, POLYGON, ShapeInput
from continuous_learning.projects.image_records import ImageRecord


def image_id(number):
    return f"{number:016x}"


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

TRIANGLE = [[0.1, 0.1], [0.6, 0.1], [0.3, 0.7]]


def block_mask(top, left, bottom, right):
    pixels = np.zeros((30, 40), dtype=bool)
    pixels[top:bottom, left:right] = True
    return pixels


def mask_files_of(labels, pid, iid):
    folder = labels.projects.path_of(pid) / "masks" / iid
    return sorted(item.name for item in folder.iterdir()) if folder.is_dir() else []


def test_imported_shapes_teach_and_a_second_import_changes_nothing(labels, shapes_project):
    pid, ids = shapes_project
    pixels = block_mask(5, 5, 15, 25)
    shapes = [ShapeInput(None, "c002", MASK, mask=pixels), ShapeInput(None, "c003", POLYGON, points=TRIANGLE)]
    first = answer_of(
        labels.import_shape_batch(
            pid, [ObjectImport(ids[0], tuple(shapes), True)], False, annotation_type=SEGMENTATION
        )
    )
    assert (first.outcome, first.previous, first.boxes) == ("set", 0, 2)
    label = labels.get(pid, ids[0], annotation_type=SEGMENTATION)
    assert label.complete and {item["via"] for item in label.objects} == {"import"}
    assert {item["source"] for item in label.objects} == {"human"}
    assert (
        answer_of(
            labels.import_shape_batch(
                pid, [ObjectImport(ids[0], tuple(shapes), True)], False, annotation_type=SEGMENTATION
            )
        ).outcome
        == "same"
    )
    other = [ShapeInput(None, "c002", MASK, mask=block_mask(0, 0, 5, 5))]
    assert (
        answer_of(
            labels.import_shape_batch(
                pid, [ObjectImport(ids[0], tuple(other), True)], False, annotation_type=SEGMENTATION
            )
        ).outcome
        == "kept"
    )
    replaced = answer_of(
        labels.import_shape_batch(
            pid, [ObjectImport(ids[0], tuple(other), True)], True, annotation_type=SEGMENTATION
        )
    )
    assert (replaced.outcome, replaced.previous, replaced.boxes) == ("replaced", 2, 1)
    assert len(mask_files_of(labels, pid, ids[0])) == 2  # the backup of the label keeps the replaced mask


def test_a_reference_of_shapes_on_a_labelled_image_counts_as_seen(labels, shapes_project):
    pid, ids = shapes_project
    triangle = [ShapeInput(None, "c002", POLYGON, points=TRIANGLE)]
    labels.set_shapes(pid, ids[0], triangle, 0, annotation_type=SEGMENTATION)
    answer_of(
        labels.import_shape_reference_batch(
            pid, [ObjectImport(ids[0], tuple(triangle), False)], "measure_all", annotation_type=SEGMENTATION
        )
    )
    stored = labels._read(pid, ids[0]).record(SEGMENTATION).reference
    assert stored is not None and stored.seen_at is not None and "source" not in stored.objects[0]
    imported = [ShapeInput(None, "c003", POLYGON, points=TRIANGLE)]
    answer_of(
        labels.import_shape_batch(
            pid, [ObjectImport(ids[1], tuple(imported), False)], False, annotation_type=SEGMENTATION
        )
    )
    same = answer_of(
        labels.import_shape_reference_batch(
            pid, [ObjectImport(ids[1], tuple(imported), False)], "measure_all", annotation_type=SEGMENTATION
        )
    )
    assert same.outcome == "same"  # already an example from the import: not also a reference
    assert labels.reserve(pid, [ids[1]], annotation_type=SEGMENTATION).boxes == 1
    with pytest.raises(ClassNotFound):
        answer_of(
            labels.import_shape_batch(
                pid,
                [ObjectImport(ids[2], (ShapeInput(None, "c001", MASK),), False)],
                False,
                annotation_type=SEGMENTATION,
            )
        )
    with pytest.raises(ImageNotFound):
        answer_of(
            labels.import_shape_reference_batch(
                pid, [ObjectImport(image_id(9), (), False)], "measure_all", annotation_type=SEGMENTATION
            )
        )


def test_a_batch_of_imported_shapes_answers_each_image_and_a_failure_does_not_stop_the_others(
    labels, shapes_project
):
    pid, ids = shapes_project
    triangle = (ShapeInput(None, "c002", POLYGON, points=TRIANGLE),)
    wanted = [ObjectImport(ids[0], triangle, False), ObjectImport(image_id(9), triangle, False)]
    answers = labels.import_shape_batch(pid, wanted, False, annotation_type=SEGMENTATION)
    assert answers[ids[0]].outcome == "set" and isinstance(answers[image_id(9)], ImageNotFound)
    kept = labels.import_shape_reference_batch(
        pid, [ObjectImport(ids[1], triangle, True)], "measure_all", annotation_type=SEGMENTATION
    )
    assert kept[ids[1]].outcome == "set"
    assert labels._read(pid, ids[1]).record(SEGMENTATION).reference.complete
