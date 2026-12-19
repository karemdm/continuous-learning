"""Tests of labeling.shapes.labels."""

import json

import numpy as np
import pytest

from continuous_learning.core.errors_data import ImageNotFound
from continuous_learning.core.errors_labels import (
    AbsentHasShapes,
    InvalidProvenance,
    InvalidRequest,
    LabelConflict,
)
from continuous_learning.core.errors_projects import (
    ClassNotFound,
    DamagedFile,
    TypeNotAvailable,
    TypeNotFound,
)
from continuous_learning.core.storage import write_json
from continuous_learning.labeling.labels import Labels
from continuous_learning.labeling.shapes.geometry import polygon_to_mask
from continuous_learning.labeling.shapes.mask_pixels import iou, mask_name
from continuous_learning.labeling.shapes.shapes import MASK, POLYGON, ShapeInput, polygon_of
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


TRIANGLE = [[0.1, 0.1], [0.6, 0.1], [0.3, 0.7]]


def block_mask(top, left, bottom, right):
    pixels = np.zeros((30, 40), dtype=bool)
    pixels[top:bottom, left:right] = True
    return pixels


def mask_files_of(labels, pid, iid):
    folder = labels.projects.path_of(pid) / "masks" / iid
    return sorted(item.name for item in folder.iterdir()) if folder.is_dir() else []


def test_shapes_have_their_own_revision_files_and_counts(labels, shapes_project):
    pid, ids = shapes_project
    labels.set_class(pid, ids[0], "c001", 0)
    pixels = block_mask(5, 5, 15, 25)
    saved = labels.set_shapes(
        pid,
        ids[0],
        [ShapeInput(None, "c002", POLYGON, points=TRIANGLE), ShapeInput(None, "c003", MASK, mask=pixels)],
        0,
        annotation_type=SEGMENTATION,
        complete=True,
    )
    assert (saved.rev, saved.state, saved.annotation_type, saved.complete) == (
        1,
        "labeled",
        SEGMENTATION,
        True,
    )
    polygon, mask = saved.objects
    assert polygon["kind"] == "polygon"
    assert mask["png"] == f"masks/{ids[0]}/" + mask_name("o2", pixels)
    assert mask_files_of(labels, pid, ids[0]) == [mask_name("o2", pixels)]
    assert labels.get(pid, ids[0]).rev == 1  # the class keeps its revision
    with pytest.raises(LabelConflict) as caught:
        labels.set_shapes(pid, ids[0], [], 0, annotation_type=SEGMENTATION)
    assert caught.value.params["current"]["type"] == SEGMENTATION
    data = json.loads(labels.path_of(pid, ids[0]).read_text(encoding="utf-8"))
    assert data["format_version"] == 2 and data["types"][SEGMENTATION]["objects"][1]["area"] == mask["area"]
    summary = labels.summary(pid, annotation_type=SEGMENTATION)
    assert summary.boxes_per_class == {"c002": 1, "c003": 1, "c004": 0, "c005": 0} and summary.complete == 1
    assert labels.status_summary(pid, annotation_type=SEGMENTATION).complete == 1
    total, page = labels.list_images(
        pid, "all", 0, 10, "c003", annotation_type=SEGMENTATION, status=["complete"]
    )
    assert total == 1 and page[0][1].boxes == (("c002", 1), ("c003", 1))
    assert labels.count_class(pid, "c003", SEGMENTATION) == 1
    assert labels.mask_file(pid, ids[0], "o2", annotation_type=SEGMENTATION).name == mask_name("o2", pixels)


def test_a_changed_mask_replaces_its_file_and_the_backup_keeps_its_own(labels, shapes_project):
    pid, ids = shapes_project
    first = block_mask(0, 0, 10, 10)
    labels.set_shapes(
        pid, ids[0], [ShapeInput(None, "c002", MASK, mask=first)], 0, annotation_type=SEGMENTATION
    )
    same = labels.set_shapes(pid, ids[0], [ShapeInput("o1", "c002", MASK)], 1, annotation_type=SEGMENTATION)
    assert same.rev == 1  # nothing changed: no write
    second = block_mask(0, 0, 20, 20)
    labels.set_shapes(
        pid, ids[0], [ShapeInput("o1", "c002", MASK, mask=second)], 1, annotation_type=SEGMENTATION
    )
    assert mask_files_of(labels, pid, ids[0]) == sorted([mask_name("o1", first), mask_name("o1", second)])
    cleared = labels.clear(pid, ids[0], 2, annotation_type=SEGMENTATION)
    assert (cleared.objects, cleared.state) == ((), "unlabeled")
    assert mask_files_of(labels, pid, ids[0]) == [mask_name("o1", second)]  # the backup points at it
    labels.path_of(pid, ids[0]).write_text("{damaged", encoding="utf-8")
    fresh = Labels(labels.projects, labels.images)
    restored = fresh.get(pid, ids[0], annotation_type=SEGMENTATION)
    assert restored.rev == 2
    assert fresh.mask_file(pid, ids[0], "o1", annotation_type=SEGMENTATION).name == mask_name("o1", second)


def test_convert_turns_a_polygon_into_a_mask_and_back(labels, shapes_project):
    pid, ids = shapes_project
    made = [ShapeInput(None, "c002", POLYGON, points=TRIANGLE, source="confirmed")]
    polygon = labels.set_shapes(pid, ids[0], made, 0, annotation_type=SEGMENTATION).objects[0]
    as_mask = labels.convert_shape(pid, ids[0], "o1", 1, "mask", annotation_type=SEGMENTATION)
    assert as_mask.objects[0]["kind"] == "mask" and as_mask.objects[0]["source"] == "corrected"
    assert labels.convert_shape(pid, ids[0], "o1", 2, "mask", annotation_type=SEGMENTATION) == as_mask
    back = labels.convert_shape(pid, ids[0], "o1", 2, "polygon", annotation_type=SEGMENTATION, tolerance=0)
    painted = polygon_to_mask(polygon_of(back.objects[0]), 40, 30)
    assert iou(painted, polygon_to_mask(polygon_of(polygon), 40, 30)) > 0.98
    assert len(mask_files_of(labels, pid, ids[0])) == 1  # the backup of the label points at the mask
    with pytest.raises(InvalidRequest):
        labels.convert_shape(pid, ids[0], "o9", 3, "mask", annotation_type=SEGMENTATION)
    with pytest.raises(InvalidRequest):
        labels.convert_shape(pid, ids[0], "o1", 3, "box", annotation_type=SEGMENTATION)
    with pytest.raises(ImageNotFound):
        labels.convert_shape(pid, "f" * 16, "o1", 3, "mask", annotation_type=SEGMENTATION)


def test_a_mask_of_two_parts_becomes_two_polygons(labels, shapes_project):
    pid, ids = shapes_project
    pixels = block_mask(0, 0, 5, 5) | block_mask(10, 10, 25, 30)
    labels.set_shapes(
        pid, ids[0], [ShapeInput(None, "c004", MASK, mask=pixels)], 0, annotation_type=SEGMENTATION
    )
    split = labels.convert_shape(pid, ids[0], "o1", 1, "polygon", annotation_type=SEGMENTATION)
    assert [item["id"] for item in split.objects] == ["o1", "o2"]
    assert [item["kind"] for item in split.objects] == ["polygon", "polygon"]


def test_semantic_regions_are_the_union_per_class_with_the_later_one_on_top(labels, shapes_project):
    pid, ids = shapes_project
    left = block_mask(0, 0, 30, 20)
    middle = block_mask(0, 10, 30, 30)
    shapes = [ShapeInput(None, "c004", MASK, mask=left), ShapeInput(None, "c005", MASK, mask=middle)]
    labels.set_shapes(pid, ids[0], shapes, 0, annotation_type=SEGMENTATION)
    assert labels.regions(pid, ids[0], annotation_type=SEGMENTATION) == {"c004": 0.25, "c005": 0.5}
    whole = [ShapeInput(None, "c004", POLYGON, points=[[0, 0], [1, 0], [1, 1], [0, 1]])]
    labels.set_shapes(pid, ids[1], whole, 0, annotation_type=SEGMENTATION)
    assert labels.regions(pid, ids[1], annotation_type=SEGMENTATION) == {"c004": 1.0}
    assert labels.regions(pid, ids[2], annotation_type=SEGMENTATION) == {}
    with pytest.raises(TypeNotAvailable):
        labels.regions(pid, ids[0], annotation_type="classification")
    with pytest.raises(ImageNotFound):
        labels.regions(pid, "f" * 16, annotation_type=SEGMENTATION)


def test_a_missing_mask_file_is_a_damaged_file(labels, shapes_project):
    pid, ids = shapes_project
    shapes = [ShapeInput(None, "c004", MASK, mask=block_mask(0, 0, 5, 5))]
    labels.set_shapes(pid, ids[0], shapes, 0, annotation_type=SEGMENTATION)
    folder = labels.projects.path_of(pid) / "masks" / ids[0]
    for item in folder.iterdir():
        item.unlink()
    with pytest.raises(DamagedFile):
        labels.regions(pid, ids[0], annotation_type=SEGMENTATION)
    with pytest.raises(DamagedFile):
        labels.mask_file(pid, ids[0], "o1", annotation_type=SEGMENTATION)
    with pytest.raises(InvalidRequest):
        labels.mask_file(pid, ids[0], "o9", annotation_type=SEGMENTATION)
    stored = labels.path_of(pid, ids[0])
    data = json.loads(stored.read_text(encoding="utf-8"))
    data["types"][SEGMENTATION]["objects"][0]["png"] = "../outside.png"
    stored.write_text(json.dumps(data), encoding="utf-8")
    fresh = Labels(labels.projects, labels.images)
    with pytest.raises(DamagedFile):
        fresh.regions(pid, ids[0], annotation_type=SEGMENTATION)
    with pytest.raises(DamagedFile):
        fresh.mask_file(pid, ids[0], "o1", annotation_type=SEGMENTATION)
    del data["types"][SEGMENTATION]["objects"][0]["png"]
    stored.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(DamagedFile):
        fresh.mask_file(pid, ids[0], "o1", annotation_type=SEGMENTATION)


def test_mask_reads_hold_the_lock_of_the_project(labels, shapes_project, monkeypatch):
    pid, ids = shapes_project
    shapes = [ShapeInput(None, "c004", MASK, mask=block_mask(0, 0, 5, 5))]
    labels.set_shapes(pid, ids[0], shapes, 0, annotation_type=SEGMENTATION, complete=True)
    held = []
    lock = labels.projects.lock
    read = labels._read
    load = labels.images.load
    monkeypatch.setattr(labels.projects, "lock", lambda project_id: HeldLock(lock(project_id)))
    monkeypatch.setattr(labels, "_read", lambda *args: held_call(held, "read", read, *args))
    monkeypatch.setattr(labels.images, "load", lambda *args: held_call(held, "load", load, *args))
    labels.mask_file(pid, ids[0], "o1", annotation_type=SEGMENTATION)
    labels.regions(pid, ids[0], annotation_type=SEGMENTATION)
    labels.shape_dataset(pid)
    assert held and all(depth > 0 for _, depth in held)


class HeldLock:
    """Count how deep the lock of the project is held while the wrapped lock is."""

    depth = 0

    def __init__(self, inner):
        self.inner = inner

    def __enter__(self):
        self.inner.__enter__()
        HeldLock.depth += 1

    def __exit__(self, *details):
        HeldLock.depth -= 1
        return self.inner.__exit__(*details)


def held_call(calls, name, function, *args):
    calls.append((name, HeldLock.depth))
    return function(*args)


def test_set_shapes_checks_the_type_the_classes_and_absent(labels, shapes_project, pid, ids):
    spid, sids = shapes_project
    good = [ShapeInput(None, "c002", POLYGON, points=TRIANGLE)]
    with pytest.raises(TypeNotAvailable):
        labels.set_shapes(spid, sids[0], [], 0, annotation_type="classification")
    with pytest.raises(ClassNotFound):
        labels.set_shapes(
            spid,
            sids[0],
            [ShapeInput(None, "c001", POLYGON, points=TRIANGLE)],
            0,
            annotation_type=SEGMENTATION,
        )
    with pytest.raises(ClassNotFound):
        labels.set_shapes(spid, sids[0], [], 0, annotation_type=SEGMENTATION, absent=["c099"])
    with pytest.raises(InvalidProvenance):
        model = [ShapeInput(None, "c002", POLYGON, points=TRIANGLE, source="model")]
        labels.set_shapes(spid, sids[0], model, 0, annotation_type=SEGMENTATION)
    with pytest.raises(ImageNotFound):
        labels.set_shapes(spid, "f" * 16, [], 0, annotation_type=SEGMENTATION)
    with pytest.raises(AbsentHasShapes):
        labels.set_shapes(spid, sids[0], good, 0, annotation_type=SEGMENTATION, absent=["c002"])
    with pytest.raises(TypeNotFound):
        labels.set_shapes(pid, ids[0], [], 0, annotation_type=SEGMENTATION)
    assert not labels.path_of(spid, sids[0]).exists()
    absent = labels.set_shapes(spid, sids[0], [], 0, annotation_type=SEGMENTATION, absent=["c003"])
    assert absent.absent == ("c003",) and absent.state == "labeled"
    assert labels.status_summary(spid, annotation_type=SEGMENTATION).in_progress == 1


def test_the_shape_dataset_reads_the_support_of_complete_images_only(labels, shapes_project, boxes_project):
    pid, ids = shapes_project
    pixels = block_mask(5, 5, 15, 25)
    labels.set_shapes(
        pid,
        ids[0],
        [ShapeInput(None, "c002", POLYGON, points=TRIANGLE), ShapeInput(None, "c003", MASK, mask=pixels)],
        0,
        annotation_type=SEGMENTATION,
        complete=True,
    )
    labels.set_shapes(  # In progress: never listed
        pid, ids[1], [ShapeInput(None, "c002", POLYGON, points=TRIANGLE)], 0, annotation_type=SEGMENTATION
    )
    labels.set_shapes(pid, ids[2], [], 0, annotation_type=SEGMENTATION, complete=True)  # No object
    view = labels.shape_dataset(pid)
    assert [line["image_id"] for line in view] == [ids[0], ids[2]]
    polygon, mask = view[0]["objects"]
    assert (polygon["kind"], polygon["class"], len(polygon["points"])) == ("polygon", "c002", 3)
    assert mask["kind"] == "mask" and mask["png"].endswith(mask_name("o2", pixels))
    assert view[0]["complete"] and view[1] == {
        "image_id": ids[2],
        "objects": [],
        "absent": [],
        "complete": True,
    }
    with pytest.raises(TypeNotAvailable):
        labels.shape_dataset(pid, annotation_type="classification")
    bpid, _ = boxes_project
    with pytest.raises(TypeNotAvailable):
        labels.shape_dataset(bpid, annotation_type="detection")
