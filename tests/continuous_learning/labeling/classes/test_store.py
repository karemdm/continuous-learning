"""Tests of labeling.classes.store."""

import json
import os
from functools import partial

import numpy as np
import pytest

from continuous_learning.core.errors_data import ImageNotFound
from continuous_learning.core.errors_labels import (
    InvalidProvenance,
    InvalidRequest,
    MaskInvalid,
    ShapeDegenerate,
)
from continuous_learning.core.errors_ml import NoSuggestion, SuggestionChanged
from continuous_learning.core.errors_projects import ClassNotFound, DamagedFile, ProjectNotFound, WriteFailed
from continuous_learning.core.storage import write_json
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.boxes.boxes import BoxInput
from continuous_learning.labeling.classes import filters as labels_module
from continuous_learning.labeling.classes import label_index as label_index_module
from continuous_learning.labeling.classes import store as store_module
from continuous_learning.labeling.classes.constants import (
    HUMAN,
)
from continuous_learning.labeling.classes.label_index import SAVE_EVERY
from continuous_learning.labeling.classes.records import LabelFile, LabelRecord
from continuous_learning.labeling.classes.review import ReviewOp
from continuous_learning.labeling.classes.summaries import ClassImport, ObjectImport, answer_of, is_image_id
from continuous_learning.labeling.labels import Labels
from continuous_learning.labeling.shapes.mask_pixels import mask_name
from continuous_learning.labeling.shapes.mask_review import MaskGuess
from continuous_learning.labeling.shapes.shapes import MASK, ShapeInput
from continuous_learning.projects.classes import Classes
from continuous_learning.projects.image_records import ImageRecord
from continuous_learning.projects.projects import Projects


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


def test_an_image_never_labelled_reads_as_revision_zero(labels, pid, ids):
    record = labels.get(pid, ids[0])
    assert (record.rev, record.state, record.image_classes, record.updated) == (0, "unlabeled", (), None)
    assert not labels.path_of(pid, ids[0]).exists()


def test_unknown_project_image_class_and_provenance(labels, pid, ids):
    with pytest.raises(ProjectNotFound):
        labels.get("p9999", ids[0])
    with pytest.raises(ImageNotFound):
        labels.get(pid, image_id(99))
    with pytest.raises(ImageNotFound):
        labels.get(pid, "../project")
    with pytest.raises(ClassNotFound):
        labels.set_class(pid, ids[0], "c099", 0)
    for source in ("model", "rejected", "robot"):
        with pytest.raises(InvalidProvenance) as caught:
            labels.set_class(pid, ids[0], "c001", 0, source)
        assert caught.value.params["value"] == source
    assert labels.get(pid, ids[0]).rev == 0


def test_bulk_labels_a_selection_and_reports_the_image_that_is_missing(labels, pid, ids):
    report = labels.bulk_set(pid, [ids[0], image_id(99), ids[1], ids[0]], "c002")
    assert report.updated == (ids[0], ids[1])
    assert [(item.image_id, item.code) for item in report.failed] == [(image_id(99), "image_not_found")]
    first = labels.get(pid, ids[0])
    assert (first.rev, first.class_label.source, first.class_label.via) == (1, "human", "batch")
    assert (
        json.loads(labels.path_of(pid, ids[1]).read_text(encoding="utf-8"))["image_classes"][0]["via"]
        == "batch"
    )
    assert labels.summary(pid).per_class == {"c001": 0, "c002": 2}


def test_bulk_replaces_any_label_and_one_damaged_file_fails_alone(labels, pid, ids):
    labels.set_class(pid, ids[0], "c001", 0)
    labels.path_of(pid, ids[1]).parent.mkdir(parents=True, exist_ok=True)
    labels.path_of(pid, ids[1]).write_text("{broken", encoding="utf-8")
    report = labels.bulk_set(pid, [ids[0], ids[1], ids[2]], "c002")
    assert report.updated == (ids[0], ids[2])
    assert [(item.image_id, item.code) for item in report.failed] == [(ids[1], "damaged_file")]
    assert labels.get(pid, ids[0]).class_label.class_id == "c002"


def write_except(original, path, error, target, data, *, backup=False):
    """Write a file as ``original`` does, but fail with ``error`` for ``path``."""
    if target == path:
        raise error
    original(target, data, backup=backup)


def failing_write(monkeypatch, path, error):
    """Make the writes of one label file fail with ``error``; the others are written."""
    write = partial(write_except, store_module.write_json, path, error)
    monkeypatch.setattr(store_module, "write_json", write)


def test_bulk_goes_in_batches_and_a_locked_file_fails_alone(labels, pid, ids, monkeypatch):
    monkeypatch.setattr(store_module, "BULK_CHUNK", 2)
    failing_write(monkeypatch, labels.path_of(pid, ids[2]), WriteFailed(labels.path_of(pid, ids[2])))
    report = labels.bulk_set(pid, [ids[4], image_id(99), *ids[:4]], "c002")
    assert report.updated == (ids[4], ids[0], ids[1], ids[3])
    assert [(item.image_id, item.code) for item in report.failed] == [
        (image_id(99), "image_not_found"),
        (ids[2], "write_failed"),
    ]
    assert labels.summary(pid).per_class == {"c001": 0, "c002": 4}
    assert labels.get(pid, ids[2]).rev == 0


def test_bulk_reports_another_failure_of_the_disk_as_that_image_failing_alone(labels, pid, ids, monkeypatch):
    failing_write(monkeypatch, labels.path_of(pid, ids[1]), OSError(5, "io"))
    report = labels.bulk_set(pid, ids[:3], "c001")
    assert report.updated == (ids[0], ids[2])
    assert [(item.image_id, item.code) for item in report.failed] == [(ids[1], "write_failed")]
    assert labels.summary(pid).per_class == {"c001": 2, "c002": 0}


def test_a_write_reads_the_file_it_replaces_only_when_the_image_has_masks(labels, pid, ids, monkeypatch):
    labels.set_class(pid, ids[0], "c001", 0)
    reads = []
    original = store_module.LabelStore._read_path
    monkeypatch.setattr(
        store_module.LabelStore,
        "_read_path",
        staticmethod(lambda path, image: reads.append(path) or original(path, image)),
    )
    labels.set_class(pid, ids[0], "c002", 1)
    assert reads == [labels.path_of(pid, ids[0])]  # the read of the current label, not a second one


def test_labels_are_kept_after_reopening_the_workspace(tmp_path):
    with Workspace.open(tmp_path / "again") as opened:
        projects = Projects(opened)
        pid = projects.create("P").id
        Classes(projects).add(pid, "A")
        ids = fake_images(projects, pid, 3)
        first = Labels(projects, Images(projects))
        first.set_class(pid, ids[0], "c001", 0)
        first.flush()
    with Workspace.open(tmp_path / "again") as opened:
        projects = Projects(opened)
        second = Labels(projects, Images(projects))
        assert second.get(pid, ids[0]).rev == 1
        assert second.summary(pid).per_class == {"c001": 1}


def test_restart_reads_no_label_file_when_the_saved_index_is_current(tmp_path, monkeypatch):
    with Workspace.open(tmp_path / "again") as opened:
        projects = Projects(opened)
        pid = projects.create("P").id
        Classes(projects).add(pid, "A")
        ids = fake_images(projects, pid, 4)
        first = Labels(projects, Images(projects))
        first.bulk_set(pid, ids, "c001")
        first.flush()
        assert (projects.path_of(pid) / "labels.index.json").is_file()
        reads = []
        original = Labels._entry_of
        monkeypatch.setattr(
            Labels,
            "_entry_of",
            staticmethod(lambda annotation_type, path: reads.append(path) or original(annotation_type, path)),
        )
        second = Labels(projects, Images(projects))
        assert second.summary(pid).labeled == 4 and reads == []
        (projects.path_of(pid) / "labels.index.json").unlink()  # the cache is disposable
        third = Labels(projects, Images(projects))
        assert third.summary(pid).labeled == 4 and len(reads) == 4


def test_the_index_is_saved_every_so_many_writes(labels, projects, pid):
    ids = fake_images(projects, pid, SAVE_EVERY + 1)
    labels.summary(pid)
    cache = projects.path_of(pid) / "labels.index.json"
    assert not cache.exists()
    labels.bulk_set(pid, ids[:SAVE_EVERY], "c001")
    assert cache.is_file()


def test_a_label_file_changed_outside_is_read_again_on_the_next_start(projects, images, pid, ids):
    first = Labels(projects, images)
    first.set_class(pid, ids[0], "c001", 0)
    first.flush()
    path = first.path_of(pid, ids[0])
    path.write_text(
        path.read_text(encoding="utf-8").replace("c001", "c002").replace('"rev": 1', '"rev": 10'), "utf-8"
    )
    assert Labels(projects, images).summary(pid).per_class == {"c001": 0, "c002": 1}


def test_a_damaged_label_is_listed_and_never_breaks_the_list(labels, pid, ids):
    labels.set_class(pid, ids[0], "c001", 0)
    labels.path_of(pid, ids[1]).write_text("{broken", encoding="utf-8")
    newer = labels.path_of(pid, ids[2])
    newer.write_text(json.dumps({"format_version": 99, "rev": 1}), encoding="utf-8")
    fresh = Labels(labels.projects, labels.images)
    summary = fresh.summary(pid)
    assert (summary.labeled, summary.unlabeled) == (1, 5)
    assert summary.damaged == (ids[1], ids[2])
    total, page = fresh.list_images(pid, "unlabeled", 0, 10)
    assert total == 5 and ids[1] in [item.id for item, _ in page]
    with pytest.raises(DamagedFile):
        fresh.get(pid, ids[1])
    with pytest.raises(DamagedFile):
        fresh.set_class(pid, ids[1], "c001", 0)
    assert fresh.support(pid) == {ids[0]: "c001"}


def test_a_label_with_the_wrong_shape_is_damaged(labels, pid, ids):
    labels.set_class(pid, ids[0], "c001", 0)
    path = labels.path_of(pid, ids[0])
    path.write_text(
        json.dumps({"format_version": 1, "rev": 1, "image_classes": [{"class": "c001"}]}), "utf-8"
    )
    with pytest.raises(DamagedFile):
        labels.get(pid, ids[0])
    path.write_text(
        json.dumps(
            {
                "format_version": 1,
                "rev": 1,
                "image_classes": [{"class": "c001", "source": "model", "at": "t"}],
            }
        ),
        "utf-8",
    )
    with pytest.raises(DamagedFile):
        labels.get(pid, ids[0])


def test_discard_ignores_ids_that_are_not_images(labels, pid, ids):
    labels.set_class(pid, ids[0], "c001", 0)
    labels.discard(pid, ["../../project", "nope", image_id(77), ids[0]])
    assert not labels.path_of(pid, ids[0]).exists() and labels.summary(pid).labeled == 0
    assert is_image_id(ids[0]) and not is_image_id("A" * 16) and not is_image_id("abc")


def test_import_class_sets_a_human_label_via_import_and_keeps_a_different_one(labels, pid, ids):
    first = labels.import_classes(pid, [ClassImport(ids[0], "c001")], False)[ids[0]]
    assert (first.outcome, first.previous) == ("set", None)
    item = labels.get(pid, ids[0]).class_label
    assert (item.class_id, item.source, item.via) == ("c001", "human", "import")
    assert labels.get(pid, ids[0]).rev == 1
    same = labels.import_classes(pid, [ClassImport(ids[0], "c001")], True)[ids[0]]
    assert (same.outcome, same.previous) == ("same", "c001") and labels.get(pid, ids[0]).rev == 1
    kept = labels.import_classes(pid, [ClassImport(ids[0], "c002")], False)[ids[0]]
    assert (kept.outcome, kept.previous) == ("kept", "c001")
    assert labels.get(pid, ids[0]).class_label.class_id == "c001" and labels.get(pid, ids[0]).rev == 1


def stamp_like_the_cache(project_folder):
    """Give each label file the mtime its row in the released cache records (a copy changes the mtime)."""
    rows = json.loads((project_folder / "labels.index.json").read_text(encoding="utf-8"))["rows"]
    for key, row in rows.items():
        mtime, size = (int(cell) for cell in row.split("|")[:2])
        path = project_folder / "labels" / f"{key}.json"
        assert path.stat().st_size == size  # the fixture is kept byte for byte
        os.utime(path, ns=(mtime, mtime))


@pytest.fixture
def with_detection(monkeypatch):
    """Let ``detection`` take image classes, so the code of a second type runs."""
    monkeypatch.setattr(labels_module, "IMAGE_CLASS_TYPES", frozenset({"classification", "detection"}))


@pytest.fixture
def two_types(projects, classes, labels, with_detection):
    """A project with two types, two classes in each and four images."""
    project = projects.create("Two", types=["classification", "detection"])
    for name in ("A", "B"):
        classes.add(project.id, name)
        classes.add(project.id, name, annotation_type="detection")
    return project.id, fake_images(projects, project.id, 4)


def test_the_released_labels_read_as_the_classification_type(released_workspace, monkeypatch):
    folder = released_workspace / "projects" / "p0001"
    stamp_like_the_cache(folder)
    reads = []
    original = Labels._entry_of
    monkeypatch.setattr(
        Labels,
        "_entry_of",
        staticmethod(lambda annotation_type, path: reads.append(path) or original(annotation_type, path)),
    )
    with Workspace.open(released_workspace) as opened:
        projects = Projects(opened)
        labels = Labels(projects, Images(projects))
        summary = labels.summary("p0001")
        assert reads == []  # the released index cache is reused as it is
        assert (summary.annotation_type, summary.total_images, summary.labeled) == ("classification", 4, 3)
        assert summary.per_class == {"c001": 1, "c002": 2}
        second = labels.get("p0001", image_id(2))
        assert (second.rev, second.class_label.class_id, second.class_label.via) == (1, "c002", "batch")
        assert second.suggestions[0]["class"] == "c001" and second.annotation_type == "classification"
        cleared = labels.get("p0001", image_id(4))
        assert (cleared.rev, cleared.state) == (2, "unlabeled")
        total, page = labels.list_images("p0001", "labeled", 0, 10, annotation_type="classification")
        assert total == 3 and [item.id for item, _ in page] == [image_id(1), image_id(2), image_id(3)]


def test_every_type_keeps_its_own_saved_index(labels, projects, images, two_types, monkeypatch):
    pid, ids = two_types
    labels.set_class(pid, ids[0], "c001", 0)
    labels.set_class(pid, ids[1], "c002", 0, annotation_type="detection")
    labels.flush()
    folder = projects.path_of(pid)
    assert (folder / "labels.index.json").is_file() and (folder / "labels.detection.index.json").is_file()
    reads = []
    original = Labels._entry_of
    monkeypatch.setattr(
        Labels,
        "_entry_of",
        staticmethod(lambda annotation_type, path: reads.append(path) or original(annotation_type, path)),
    )
    again = Labels(projects, images)
    assert again.summary(pid, annotation_type="detection").labeled == 1 and reads == []
    assert again.summary(pid).labeled == 1 and reads == []


def test_clear_type_empties_the_blocks_with_a_new_revision(labels, projects, two_types):
    pid, ids = two_types
    labels.set_class(pid, ids[0], "c001", 0)
    labels.set_class(pid, ids[0], "c002", 0, annotation_type="detection")
    labels.suggest(pid, ids[1], "c004", 0.5, 1, "r1", annotation_type="detection")
    labels.summary(pid, annotation_type="detection")
    labels.flush()
    (labels.path_of(pid, ids[2]).parent / f"{ids[2]}.json").write_text("{broken", encoding="utf-8")
    (labels.path_of(pid, ids[2]).parent / "notes.json").write_text("{}", encoding="utf-8")
    assert labels.clear_type(pid, "detection") == 2
    assert not (projects.path_of(pid) / "labels.detection.index.json").exists()
    emptied = labels.get(pid, ids[0], annotation_type="detection")
    assert (emptied.rev, emptied.state, emptied.suggestions) == (2, "unlabeled", ())
    assert labels.get(pid, ids[1], annotation_type="detection").suggestions == ()
    assert labels.get(pid, ids[0]).class_label.class_id == "c001"  # the other type is untouched
    assert labels.clear_type(pid, "detection") == 0


def test_clear_type_of_classification_keeps_the_files(labels, two_types):
    pid, ids = two_types
    labels.set_class(pid, ids[0], "c001", 0)
    assert labels.clear_type(pid, "classification") == 1
    data = json.loads(labels.path_of(pid, ids[0]).read_text(encoding="utf-8"))
    assert (data["rev"], data["image_classes"]) == (2, [])


def test_a_project_without_labels_has_nothing_to_clear(labels, pid):
    assert labels.clear_type(pid, "classification") == 0


def test_label_files_round_trip_and_bad_type_blocks_are_damaged(labels, pid, ids):
    box = {"id": "o1", "kind": "box", "class": "c009"}
    record = LabelRecord(ids[0], 3, objects=(box,), annotation_type="x")
    stored = LabelFile(ids[0]).with_record(record)
    data = stored.to_json()
    assert data["format_version"] == 2 and data["rev"] == 0 and data["types"]["x"]["state"] == "labeled"
    assert LabelFile.from_json(ids[0], data).record("x") == record
    assert record.entry().objects == 1 and record.entry().started and not record.entry().labeled
    for bad in ({"classification": data["types"]["x"]}, ["x"]):
        path = labels.path_of(pid, ids[0])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({**data, "types": bad}), encoding="utf-8")
        with pytest.raises(DamagedFile):
            labels.get(pid, ids[0])


def guess(class_id, level="likely", model=1):
    return {"class": class_id, "score": 0.8, "level": level, "margin": 0.3, "model": model, "run": "j0001"}


def test_many_guesses_are_stored_for_the_images_nobody_labelled(labels, pid, ids):
    taught = labels.set_class(pid, ids[0], "c001", 0)
    written = labels.suggest_many(
        pid,
        [(ids[0], guess("c002")), (ids[1], guess("c002", "uncertain")), (ids[2], guess("c001", "dont_know"))],
    )
    assert written == 2  # the labelled image keeps its file as it is
    assert labels.get(pid, ids[0]) == taught and labels.get(pid, ids[0]).suggestions == ()
    stored = labels.get(pid, ids[1])
    assert (stored.rev, stored.state) == (0, "unlabeled")
    assert stored.suggestions[0] == {"id": "s1", "kind": "class", **guess("c002", "uncertain")}
    entry = labels.list_images(pid, "all", 0, 10)[1][1][1]
    assert (entry.suggested, entry.level) == ("c002", "uncertain")
    assert labels.suggest_many(pid, [(ids[1], guess("c001"))]) == 1  # a new round replaces the guess
    assert labels.get(pid, ids[1]).suggestions[0]["class"] == "c001"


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


def test_imported_boxes_are_human_via_import_and_leave_the_class_alone(labels, boxes_project):
    pid, ids = boxes_project
    labels.set_class(pid, ids[0], "c001", 0)
    done = answer_of(
        labels.import_box_batch(
            pid, [ObjectImport(ids[0], (box("c002", [0.1, 0.1, 0.5, 0.5]),), True)], False
        )
    )
    assert (done.outcome, done.previous, done.boxes) == ("set", 0, 1)
    saved = labels.get(pid, ids[0], annotation_type="detection")
    assert saved.rev == 1 and saved.complete and saved.objects[0]["source"] == "human"
    assert saved.objects[0]["via"] == "import" and saved.objects[0]["id"] == "o1"
    assert labels.get(pid, ids[0]).rev == 1  # the class keeps its revision
    again = answer_of(
        labels.import_box_batch(
            pid, [ObjectImport(ids[0], (box("c002", [0.1, 0.1, 0.5, 0.5]),), True)], False
        )
    )
    assert again.outcome == "same" and labels.get(pid, ids[0], annotation_type="detection").rev == 1


def box_answer(*boxes, model=2, run="j9"):
    return {"boxes": [dict(item) for item in boxes], "model": model, "run": run}


LIKELY_BOX = {"class": "c002", "bbox": [0.1, 0.1, 0.5, 0.5], "score": 0.9, "level": "likely"}

UNSURE_BOX = {"class": "c003", "bbox": [0.5, 0.5, 0.4, 0.4], "score": 0.4, "level": "uncertain"}


def test_a_check_flags_only_the_images_marked_as_having_no_object_and_keeps_their_label(
    labels, boxes_project
):
    pid, ids = boxes_project
    nothing = labels.set_boxes(pid, ids[0], [], 0, complete=True)
    labels.set_boxes(pid, ids[1], [], 0, absent=["c002"])
    labels.set_boxes(
        pid, ids[2], [box("c002", [0.1, 0.1, 0.5, 0.5])], 0, complete=True
    )  # boxes: never checked
    answers = [(image_id, box_answer(LIKELY_BOX, UNSURE_BOX)) for image_id in ids[:4]]
    assert labels.suggest_checks_many(pid, answers, annotation_type="detection") == 2
    first = labels.get(pid, ids[0], annotation_type="detection")
    assert (first.rev, first.complete, first.objects) == (nothing.rev, True, ())
    assert [(item["class"], item["check"]) for item in first.suggestions] == [("c003", True), ("c002", True)]
    absent = labels.get(pid, ids[1], annotation_type="detection")
    assert [item["class"] for item in absent.suggestions] == ["c002"]  # only the class marked absent
    assert labels.get(pid, ids[2], annotation_type="detection").suggestions == ()
    assert labels.get(pid, ids[3], annotation_type="detection").suggestions == ()  # nobody labelled it
    assert labels.review_summary(pid, annotation_type="detection").check == 2
    total, page = labels.list_images(
        pid, "all", 0, 10, annotation_type="detection", suggested=True, check=True
    )
    assert total == 2 and [record.id for record, _ in page] == ids[:2]
    assert labels.suggest_checks_many(pid, [(ids[0], box_answer(model=3))], annotation_type="detection") == 0
    assert labels.get(pid, ids[0], annotation_type="detection").suggestions == ()  # nothing found any more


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


def test_a_removed_image_takes_its_masks(labels, shapes_project):
    pid, ids = shapes_project
    pixels = block_mask(0, 0, 10, 10)
    shapes = [ShapeInput(None, "c002", MASK, mask=pixels), ShapeInput(None, "c004", MASK, mask=pixels)]
    labels.set_shapes(pid, ids[1], shapes, 0, annotation_type=SEGMENTATION)
    assert mask_files_of(labels, pid, ids[1]) == [mask_name("o1", pixels), mask_name("o2", pixels)]
    labels.discard(pid, [ids[1]])
    assert not (labels.projects.path_of(pid) / "masks" / ids[1]).exists()


def test_imported_shapes_kept_to_measure_stay_hidden_then_promote_and_reserve(labels, shapes_project):
    pid, ids = shapes_project
    pixels = block_mask(5, 5, 15, 25)
    shapes = [ShapeInput(None, "c004", MASK, mask=pixels)]
    kept = answer_of(
        labels.import_shape_reference_batch(
            pid, [ObjectImport(ids[1], tuple(shapes), True)], "measure_some", annotation_type=SEGMENTATION
        )
    )
    assert (kept.outcome, kept.boxes) == ("set", 1)
    again = answer_of(
        labels.import_shape_reference_batch(
            pid, [ObjectImport(ids[1], tuple(shapes), True)], "measure_some", annotation_type=SEGMENTATION
        )
    )
    assert again.outcome == "same"
    label = labels.get(pid, ids[1], annotation_type=SEGMENTATION)
    assert (label.objects, label.state, label.rev) == ((), "unlabeled", 0)  # hidden from Label
    assert len(mask_files_of(labels, pid, ids[1])) == 1  # the reference keeps its file
    summary = labels.summary(pid, annotation_type=SEGMENTATION)
    assert summary.reference.total == 1 and summary.reference.per_class["c004"] == 1
    assert labels.regions(pid, ids[1], annotation_type=SEGMENTATION) == {}
    promoted = labels.promote_reference(pid, [ids[1]], annotation_type=SEGMENTATION)
    assert promoted.updated == (ids[1],)
    label = labels.get(pid, ids[1], annotation_type=SEGMENTATION)
    assert label.complete and [item["via"] for item in label.objects] == ["import"]
    assert labels.mask_file(pid, ids[1], label.objects[0]["id"], annotation_type=SEGMENTATION).is_file()
    reserved = labels.reserve(pid, [ids[1]], annotation_type=SEGMENTATION)
    assert (reserved.updated, reserved.boxes) == ((ids[1],), 1)
    assert labels.get(pid, ids[1], annotation_type=SEGMENTATION).objects == ()
    assert len(mask_files_of(labels, pid, ids[1])) == 1
    assert labels.reserve(pid, [ids[2]], annotation_type=SEGMENTATION).failed[0].code == "not_reservable"
    assert (
        labels.promote_reference(pid, [ids[2]], annotation_type=SEGMENTATION).failed[0].code == "no_reference"
    )


def mask_guess(class_id, mask, score=0.5, level="uncertain"):
    return MaskGuess(class_id, mask, score, level)


def two_part_region():
    pixels = block_mask(0, 0, 6, 6)
    pixels |= block_mask(20, 20, 26, 36)
    return pixels


def suggest_for_review(labels, pid, iid, kind="mask", run="j1"):
    guesses = [
        mask_guess("c002", block_mask(0, 0, 10, 10), 0.9, "likely"),
        mask_guess("c003", block_mask(15, 15, 25, 35), 0.4, "uncertain"),
    ]
    if kind == "region":
        guesses = [mask_guess("c002", two_part_region(), 0.8, "likely")]
    labels.suggest_masks_many(pid, [(iid, guesses, 2, run)], kind=kind, annotation_type=SEGMENTATION)
    return labels.get(pid, iid, annotation_type=SEGMENTATION)


def test_a_correction_changes_the_class_or_the_pixels_and_follows_the_rules(labels, shapes_project):
    pid, ids = shapes_project
    shown = suggest_for_review(labels, pid, ids[0])
    review = partial(labels.review, pid, ids[0], shown.rev, annotation_type=SEGMENTATION)
    with pytest.raises(InvalidRequest):
        review([ReviewOp("s1", "correct", "c003")])  # the suggested class and no edit: an accept
    with pytest.raises(InvalidRequest):
        review([ReviewOp("s1", "accept", mask=block_mask(0, 0, 3, 3))])
    with pytest.raises(InvalidRequest):
        review([ReviewOp("s1", "accept", bbox=(0.0, 0.0, 0.5, 0.5))])
    with pytest.raises(InvalidRequest):
        review([ReviewOp("s1", "accept")], use_as_example=True)
    with pytest.raises(InvalidRequest):
        review([ReviewOp("s1", "reject")], batch=True)
    with pytest.raises(ClassNotFound):
        review([ReviewOp("s1", "correct", "c999")])
    with pytest.raises(NoSuggestion):
        review([ReviewOp("s9", "accept")])
    with pytest.raises(MaskInvalid):
        review([ReviewOp("s1", "correct", "c004", mask=np.ones((5, 5), dtype=bool))])
    with pytest.raises(ShapeDegenerate):
        review([ReviewOp("s1", "correct", "c004", mask=np.zeros((30, 40), dtype=bool))])
    assert labels.get(pid, ids[0], annotation_type=SEGMENTATION).rev == shown.rev  # nothing was written


def test_a_region_with_one_part_becomes_one_polygon_that_keeps_its_suggestion(labels, shapes_project):
    pid, ids = shapes_project
    labels.suggest_masks_many(
        pid,
        [(ids[0], [mask_guess("c002", block_mask(3, 3, 9, 9))], 2, "j1")],
        kind="region",
        annotation_type=SEGMENTATION,
    )
    shown = labels.get(pid, ids[0], annotation_type=SEGMENTATION)
    saved = labels.review(pid, ids[0], shown.rev, [ReviewOp("s1", "accept")], annotation_type=SEGMENTATION)
    assert [(item["kind"], item["from"]["png"]) for item in saved.objects] == [
        ("polygon", shown.suggestions[0]["png"])
    ]


def test_an_answer_to_a_suggestion_of_an_older_run_is_refused_and_nothing_is_written(labels, shapes_project):
    pid, ids = shapes_project
    shown = suggest_for_review(labels, pid, ids[0], run="j1")
    newer = [mask_guess("c002", block_mask(2, 2, 12, 12), 0.7, "likely")]
    labels.suggest_masks_many(pid, [(ids[0], newer, 3, "j2")], kind="mask", annotation_type=SEGMENTATION)
    with pytest.raises(SuggestionChanged) as raised:
        labels.review(
            pid, ids[0], shown.rev, [ReviewOp("s1", "accept")], annotation_type=SEGMENTATION, run="j1"
        )
    assert raised.value.params["run"] == "j2"
    assert labels.get(pid, ids[0], annotation_type=SEGMENTATION).objects == ()


class WriteDuringRead:
    """Stands for ``read_json``: the first call reads the file, then writes before giving the content."""

    def __init__(self, real, write):
        self.real = real
        self.write = write
        self.done = False

    def __call__(self, *args, **kwargs):
        data = self.real(*args, **kwargs)
        if not self.done:
            self.done = True
            self.write()
        return data


def same_stamp(info):
    return (1, 1)


def classes_of(labels, pid, ids):
    records = labels.stamped_records(pid, "classification", ids, started=True)
    return [[item.class_id for item in record.image_classes] for _, record in records]


def test_a_label_written_with_the_same_stamp_is_read_and_a_read_it_overtakes_is_not_kept(
    projects, images, pid, ids, monkeypatch
):
    monkeypatch.setattr(store_module, "file_stamp", same_stamp)
    monkeypatch.setattr(label_index_module, "file_stamp", same_stamp)
    Labels(projects, images).set_class(pid, ids[0], "c001", 0)
    labels = Labels(projects, images)
    assert labels.revisions(pid, "classification") == {ids[0]: 1}  # the index is read before the files
    overtake = WriteDuringRead(store_module.read_json, lambda: labels.set_class(pid, ids[0], "c002", 1))
    monkeypatch.setattr(store_module, "read_json", overtake)
    assert classes_of(labels, pid, ids) == [["c001"]]  # this read started before the write
    assert classes_of(labels, pid, ids) == [["c002"]]
    labels.set_class(pid, ids[0], "c001", 2)
    assert classes_of(labels, pid, ids) == [["c001"]]
