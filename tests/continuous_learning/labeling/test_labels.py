import json
import os
import time
from functools import partial
from pathlib import Path

import numpy as np
import pytest

from continuous_learning.core.errors import (
    AbsentHasBoxes,
    AbsentHasShapes,
    BoxDegenerate,
    BoxOutside,
    ClassInUse,
    ClassNotFound,
    DamagedFile,
    ImageNotFound,
    InvalidProvenance,
    InvalidRequest,
    LabelConflict,
    LabelProtected,
    MaskInvalid,
    NoSuggestion,
    NothingToUndo,
    ProjectNotFound,
    ShapeDegenerate,
    SuggestionChanged,
    TypeNotAvailable,
    TypeNotFound,
    WriteFailed,
)
from continuous_learning.core.storage import write_json
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.images import ImageRecord, Images
from continuous_learning.labeling import labels as labels_module
from continuous_learning.labeling.boxes.boxes import BoxInput
from continuous_learning.labeling.classes.label_index import SAVE_EVERY, LabelEntry, LabelIndex, save_cache
from continuous_learning.labeling.classes.review import ReviewOp
from continuous_learning.labeling.labels import (
    ACCEPTED_BATCH,
    CONFIRMED,
    CORRECTED,
    HISTORY_MAX,
    HUMAN,
    LABEL_SOURCES,
    SOURCES,
    LabelFile,
    LabelRecord,
    Labels,
    cache_name,
    derive_support,
    ensure_image_class_type,
    is_image_id,
)
from continuous_learning.labeling.shapes.geometry import polygon_to_mask
from continuous_learning.labeling.shapes.mask_pixels import iou, mask_name
from continuous_learning.labeling.shapes.mask_review import MaskGuess
from continuous_learning.labeling.shapes.shapes import MASK, POLYGON, ShapeInput, polygon_of
from continuous_learning.projects import projects as projects_module
from continuous_learning.projects.classes import Classes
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


@pytest.fixture
def workspace(tmp_path):
    with Workspace.open(tmp_path / "ws") as opened:
        yield opened


@pytest.fixture
def projects(workspace):
    return Projects(workspace)


@pytest.fixture
def images(projects):
    return Images(projects)


@pytest.fixture
def labels(projects, images):
    store = Labels(projects, images)
    images.add_removal_listener(store.discard)
    return store


@pytest.fixture
def classes(projects, labels):
    return Classes(projects, labels.count_class)


@pytest.fixture
def project(projects, classes):
    created = projects.create("Flowers")
    classes.add(created.id, "Rose")
    classes.add(created.id, "Tulip")
    return created


@pytest.fixture
def pid(project):
    return project.id


@pytest.fixture
def ids(projects, pid):
    return fake_images(projects, pid, 6)


def test_an_image_never_labelled_reads_as_revision_zero(labels, pid, ids):
    record = labels.get(pid, ids[0])
    assert (record.rev, record.state, record.image_classes, record.updated) == (0, "unlabeled", (), None)
    assert not labels.path_of(pid, ids[0]).exists()


def test_set_get_and_clear_with_revisions_and_history(labels, pid, ids):
    first = labels.set_class(pid, ids[0], "c001", 0)
    assert (first.rev, first.state) == (1, "labeled")
    assert first.class_label.class_id == "c001" and first.class_label.source == "human"
    assert first.updated["by"] == "human" and first.updated["at"] == first.class_label.at
    second = labels.set_class(pid, ids[0], "c002", 1)
    assert second.rev == 2 and labels.get(pid, ids[0]) == second
    cleared = labels.clear(pid, ids[0], 2)
    assert (cleared.rev, cleared.state, cleared.image_classes) == (3, "unlabeled", ())
    assert labels.path_of(pid, ids[0]).is_file()  # the file stays, so a rev is never reused
    assert labels.set_class(pid, ids[0], "c001", 3).rev == 4


def test_file_has_the_documented_shape(labels, pid, ids):
    labels.set_class(pid, ids[0], "c002", 0)
    data = json.loads(labels.path_of(pid, ids[0]).read_text(encoding="utf-8"))
    assert data["format_version"] == 1 and data["image_id"] == ids[0] and data["rev"] == 1
    assert data["state"] == "labeled" and data["objects"] == [] and data["suggestions"] == []
    assert data["rejected_suggestions"] == []
    assert data["image_classes"][0].keys() == {"class", "source", "at"}
    assert data["image_classes"][0]["class"] == "c002"


def test_clearing_an_image_without_a_file_writes_nothing(labels, pid, ids):
    record = labels.clear(pid, ids[0], 0)
    assert record.rev == 0 and not labels.path_of(pid, ids[0]).exists()
    with pytest.raises(LabelConflict):
        labels.clear(pid, ids[0], 1)


def test_two_writers_the_second_gets_a_conflict_with_the_current_label(labels, pid, ids):
    seen_by_a = seen_by_b = labels.get(pid, ids[0]).rev
    labels.set_class(pid, ids[0], "c001", seen_by_a)
    with pytest.raises(LabelConflict) as caught:
        labels.set_class(pid, ids[0], "c002", seen_by_b)
    error = caught.value
    assert error.code == "label_conflict"
    assert (error.params["rev"], error.params["current_rev"]) == (0, 1)
    assert error.params["current"]["image_classes"][0]["class"] == "c001"
    assert labels.get(pid, ids[0]).class_label.class_id == "c001"  # the loser changed nothing
    with pytest.raises(LabelConflict):
        labels.clear(pid, ids[0], seen_by_b)
    assert labels.set_class(pid, ids[0], "c002", error.params["current_rev"]).rev == 2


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


def test_provenance_values_are_the_ones_of_d5():
    assert SOURCES == ("human", "corrected", "confirmed", "accepted_batch", "model", "rejected")
    assert LABEL_SOURCES == SOURCES[:4]


@pytest.mark.parametrize("source", ["human", "corrected", "confirmed", "accepted_batch"])
def test_every_label_provenance_can_be_stored_and_read_back(labels, pid, ids, source):
    labels.set_class(pid, ids[0], "c001", 0, source)
    assert labels.get(pid, ids[0]).class_label.source == source
    assert labels.summary(pid).labeled == 1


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


def test_a_batch_that_replaces_a_persons_class_keeps_the_class_it_replaced(labels, pid, ids):
    labels.set_class(pid, ids[0], "c001", 0)
    labels.bulk_set(pid, [ids[0]], "c002")
    after = labels.get(pid, ids[0])
    assert after.class_label.class_id == "c002" and after.rev == 2
    (item,) = after.history
    assert (item["class"], item["source"], item["replaced_by"], item["replaced_via"]) == (
        "c001",
        "human",
        "human",
        "batch",
    )
    assert item["replaced_at"] == after.class_label.at and "via" not in item
    stored = json.loads(labels.path_of(pid, ids[0]).read_text(encoding="utf-8"))
    assert stored["history"] == [item]


def test_the_history_follows_every_replace_and_clear_and_nothing_else(labels, pid, ids):
    labels.set_class(pid, ids[0], "c001", 0)
    assert labels.get(pid, ids[0]).history == ()  # a first label replaces nothing
    labels.set_class(pid, ids[0], "c002", 1, CORRECTED)
    labels.suggest(pid, ids[0], "c001", 0.9, 1, "r1")
    labels.set_class(pid, ids[0], "c002", 2, CORRECTED)  # the same class and source: no write, no history
    cleared = labels.clear(pid, ids[0], 2)
    assert [(item["class"], item["source"], item["replaced_by"]) for item in cleared.history] == [
        ("c001", "human", "corrected"),
        ("c002", "corrected", "human"),
    ]
    assert "replaced_via" not in cleared.history[0]
    assert labels.get(pid, ids[0]).history == cleared.history


def test_the_history_keeps_the_last_items_only(labels, pid, ids):
    rev = 0
    for turn in range(HISTORY_MAX + 3):
        rev = labels.set_class(pid, ids[0], "c001" if turn % 2 == 0 else "c002", rev).rev
    history = labels.get(pid, ids[0]).history
    assert len(history) == HISTORY_MAX
    assert history[-1]["class"] == "c002"  # the class the last write replaced


def test_a_label_without_history_keeps_the_shape_of_the_released_files(labels, pid, ids):
    labels.set_class(pid, ids[0], "c001", 0)
    data = json.loads(labels.path_of(pid, ids[0]).read_text(encoding="utf-8"))
    assert "history" not in data and data["format_version"] == 1


def test_bulk_needs_a_known_project_and_class(labels, pid, ids):
    with pytest.raises(ClassNotFound):
        labels.bulk_set(pid, ids, "c099")
    with pytest.raises(ProjectNotFound):
        labels.bulk_set("p9999", ids, "c001")
    assert labels.summary(pid).labeled == 0


def test_class_with_labels_cannot_be_deleted_until_they_are_gone(labels, classes, projects, pid, ids):
    labels.bulk_set(pid, ids[:3], "c001")
    with pytest.raises(ClassInUse) as caught:
        classes.delete(pid, "c001")
    assert caught.value.params == {"name": "Rose", "count": 3}
    classes.delete(pid, "c002")  # no labels: free to go
    for image in ids[:3]:
        labels.clear(pid, image, 1)
    classes.delete(pid, "c001")
    assert projects.get(pid).classes == ()


def test_renaming_and_recolouring_a_class_does_not_touch_the_labels(labels, classes, pid, ids):
    labels.set_class(pid, ids[0], "c001", 0)
    path = labels.path_of(pid, ids[0])
    before = path.read_bytes()
    classes.rename(pid, "c001", "Red rose")
    classes.recolor(pid, "c001", "#112233")
    assert path.read_bytes() == before
    assert labels.summary(pid).per_class["c001"] == 1


def test_summary_and_filters_give_golden_numbers(labels, pid, ids):
    labels.set_class(pid, ids[0], "c001", 0)
    labels.set_class(pid, ids[1], "c001", 0)
    labels.set_class(pid, ids[2], "c002", 0)
    labels.set_class(pid, ids[3], "c002", 0)
    labels.clear(pid, ids[3], 1)  # cleared: back to unlabeled
    summary = labels.summary(pid)
    assert (summary.total_images, summary.labeled, summary.unlabeled) == (6, 3, 3)
    assert summary.per_class == {"c001": 2, "c002": 1} and summary.damaged == ()
    total, page = labels.list_images(pid, "labeled", 0, 10)
    assert total == 3 and [item.id for item, _ in page] == ids[:3]
    assert [entry.class_id for _, entry in page] == ["c001", "c001", "c002"]
    total, page = labels.list_images(pid, "unlabeled", 0, 10)
    assert total == 3 and [item.id for item, _ in page] == ids[3:]
    assert page[0][1].class_id is None  # the cleared image keeps an entry without class
    assert page[1][1] is None  # never labelled: no entry
    total, page = labels.list_images(pid, "all", 4, 10)
    assert total == 6 and [item.id for item, _ in page] == ids[4:]
    total, page = labels.list_images(pid, "unlabeled", 1, 1)
    assert total == 3 and [item.id for item, _ in page] == [ids[4]]


def test_reference_ids_are_the_images_with_a_reference_nobody_labelled(labels, pid, ids):
    labels.import_reference(pid, ids[0], "c001", "measure_all")
    labels.import_reference(pid, ids[1], "c002", "measure_all")
    assert labels.reference_ids(pid, "classification") == {ids[0], ids[1]}
    labels.set_class(pid, ids[1], "c001", 0)  # a person labels it: it leaves the evaluation
    assert labels.reference_ids(pid, "classification") == {ids[0]}
    labels.discard(pid, [ids[0]])
    assert labels.reference_ids(pid, "classification") == set()
    with pytest.raises(TypeNotFound):
        labels.reference_ids(pid, "detection")


def test_labeled_ids_come_from_the_index_and_only_images_of_the_project(labels, pid, ids):
    labels.set_class(pid, ids[0], "c001", 0)
    labels.set_class(pid, ids[2], "c002", 0)
    labels.set_class(pid, ids[3], "c002", 0)
    labels.clear(pid, ids[3], 1)
    assert labels.labeled_ids(pid, "classification") == {ids[0], ids[2]}
    labels.discard(pid, [ids[2]])
    assert labels.labeled_ids(pid, "classification") == {ids[0]}
    with pytest.raises(TypeNotFound):
        labels.labeled_ids(pid, "detection")
    with pytest.raises(ProjectNotFound):
        labels.labeled_ids("p9999", "classification")


def test_the_list_can_be_limited_to_some_images_in_their_order(labels, pid, ids):
    labels.set_class(pid, ids[1], "c001", 0)
    labels.set_class(pid, ids[4], "c001", 0)
    chosen = [ids[4], ids[1], ids[2], "f" * 16]  # an id the project lacks is skipped
    total, page = labels.list_images(pid, "all", 0, 10, only=chosen)
    assert total == 3 and [item.id for item, _ in page] == [ids[4], ids[1], ids[2]]
    total, page = labels.list_images(pid, "labeled", 0, 10, only=chosen)
    assert total == 2 and [item.id for item, _ in page] == [ids[4], ids[1]]
    total, page = labels.list_images(pid, "unlabeled", 0, 10, only=chosen)
    assert total == 1 and [item.id for item, _ in page] == [ids[2]]
    total, page = labels.list_images(pid, "all", 1, 1, class_id="c001", only=chosen)
    assert total == 2 and [item.id for item, _ in page] == [ids[1]]
    assert labels.list_images(pid, "all", 0, 10, only=[]) == (0, [])


def test_the_list_filters_by_class(labels, pid, ids):
    labels.set_class(pid, ids[0], "c001", 0)
    labels.set_class(pid, ids[2], "c002", 0)
    labels.set_class(pid, ids[3], "c001", 0)
    total, page = labels.list_images(pid, "all", 0, 10, class_id="c001")
    assert total == 2 and [item.id for item, _ in page] == [ids[0], ids[3]]
    assert labels.list_images(pid, "unlabeled", 0, 10, "c001") == (0, [])  # the class composes with the state
    total, page = labels.list_images(pid, "labeled", 1, 10, "c001")
    assert total == 2 and [item.id for item, _ in page] == [ids[3]]
    assert labels.list_images(pid, "all", 0, 10, "c099") == (0, [])


def test_the_list_filters_by_part_of_the_file_name_and_composes_with_the_rest(labels, pid, ids):
    labels.set_class(pid, ids[2], "c001", 0)
    labels.set_class(pid, ids[4], "c001", 0)
    total, page = labels.list_images(pid, "all", 0, 10, name="3.jpg")
    assert total == 1 and [item.id for item, _ in page] == [ids[2]]
    total, page = labels.list_images(
        pid, "all", 0, 10, name="  .JPG "
    )  # case and surrounding spaces do not matter
    assert total == 6 and len(page) == 6
    assert (
        labels.list_images(pid, "all", 0, 10, name="   ")[0] == 6
        and labels.list_images(pid, "all", 0, 10, name="")[0] == 6
    )
    assert labels.list_images(pid, "all", 0, 10, name="nothing") == (0, [])
    assert labels.list_images(pid, "unlabeled", 0, 10, name="3") == (
        0,
        [],
    )  # the name composes with the state
    total, page = labels.list_images(pid, "labeled", 0, 10, class_id="c001", name="5")
    assert total == 1 and [item.id for item, _ in page] == [ids[4]]
    total, page = labels.list_images(pid, "all", 0, 10, only=[ids[4], ids[2], ids[0]], name="jpg")
    assert [item.id for item, _ in page] == [ids[4], ids[2], ids[0]]  # the order of the scope stays
    assert labels.list_images(pid, "all", 0, 10, only=[ids[0]], name="3") == (0, [])
    total, page = labels.list_images(pid, "all", 1, 1, name="jpg")
    assert total == 6 and [item.id for item, _ in page] == [ids[1]]


def test_summary_of_a_project_without_images_or_labels(labels, projects, pid):
    summary = labels.summary(pid)
    assert (summary.total_images, summary.labeled, summary.unlabeled) == (0, 0, 0)
    assert summary.per_class == {"c001": 0, "c002": 0}
    assert labels.list_images(pid, "all", 0, 10) == (0, [])


def test_support_follows_the_provenance(labels, pid, ids):
    labels.set_class(pid, ids[0], "c001", 0, HUMAN)
    labels.set_class(pid, ids[1], "c002", 0, CORRECTED)
    labels.set_class(pid, ids[2], "c001", 0, CONFIRMED)
    labels.set_class(pid, ids[3], "c002", 0, ACCEPTED_BATCH)
    labels.suggest(pid, ids[4], "c001", 0.9, 1, "r1")
    assert labels.support(pid) == {ids[0]: "c001", ids[1]: "c002", ids[2]: "c001"}
    assert labels.support(pid, include_batch_accepted=True) == {
        ids[0]: "c001",
        ids[1]: "c002",
        ids[2]: "c001",
        ids[3]: "c002",
    }


def test_derive_support_is_pure_and_skips_images_without_a_class():
    entries = [
        LabelRecord("a").entry(),
        LabelRecord("b", 1).entry(),
    ]
    assert derive_support(entries) == {}
    assert derive_support([]) == {}


def test_accepting_in_bulk_never_replaces_what_a_person_decided(labels, pid, ids):
    labels.set_class(pid, ids[0], "c001", 0, HUMAN)
    with pytest.raises(LabelProtected) as caught:
        labels.set_class(pid, ids[0], "c002", 1, ACCEPTED_BATCH)
    assert caught.value.params == {"image": ids[0], "source": "human"}
    assert labels.get(pid, ids[0]).class_label.class_id == "c001"
    labels.set_class(pid, ids[1], "c001", 0, ACCEPTED_BATCH)
    assert labels.set_class(pid, ids[1], "c002", 1, ACCEPTED_BATCH).rev == 2
    assert labels.set_class(pid, ids[1], "c001", 2, CORRECTED).class_label.source == "corrected"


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


def test_removing_images_removes_their_labels(labels, images, pid, ids):
    labels.bulk_set(pid, ids, "c001")
    assert images.remove(pid, [ids[0], ids[1]]) == [ids[0], ids[1]]
    assert not labels.path_of(pid, ids[0]).exists()
    assert labels.path_of(pid, ids[2]).exists()
    summary = labels.summary(pid)
    assert (summary.total_images, summary.labeled, summary.per_class["c001"]) == (4, 4, 4)
    assert labels.count_class(pid, "c001") == 4


def test_a_label_of_an_image_the_project_no_longer_lists_is_ignored(labels, projects, pid, ids):
    labels.bulk_set(pid, ids, "c001")
    fake_images(projects, pid, 4)  # the index lost two images behind the labels' back
    summary = labels.summary(pid)
    assert (summary.total_images, summary.labeled, summary.per_class["c001"]) == (4, 4, 4)
    assert set(labels.support(pid)) == set(ids[:4]) and labels.count_class(pid, "c001") == 4
    with pytest.raises(ImageNotFound):
        labels.get(pid, ids[5])


def test_discard_ignores_ids_that_are_not_images(labels, pid, ids):
    labels.set_class(pid, ids[0], "c001", 0)
    labels.discard(pid, ["../../project", "nope", image_id(77), ids[0]])
    assert not labels.path_of(pid, ids[0]).exists() and labels.summary(pid).labeled == 0
    assert is_image_id(ids[0]) and not is_image_id("A" * 16) and not is_image_id("abc")


def test_labels_can_be_edited_while_a_job_uses_the_project(labels, projects, pid, ids):
    projects.mark_busy(pid, "import")
    assert labels.set_class(pid, ids[0], "c001", 0).rev == 1
    assert labels.bulk_set(pid, ids[1:3], "c002").updated == tuple(ids[1:3])
    assert labels.clear(pid, ids[0], 1).rev == 2


def test_deleting_a_project_moves_its_labels_to_the_trash_and_refuses_new_ones(labels, projects, pid, ids):
    labels.set_class(pid, ids[0], "c001", 0)
    trashed = projects.delete(pid)
    assert (trashed / "labels" / f"{ids[0]}.json").is_file()
    with pytest.raises(ProjectNotFound):
        labels.set_class(pid, ids[0], "c001", 1)
    labels.flush()  # a project that is gone has nothing to save
    assert not projects.path_of(pid).exists()


def test_5000_labels_summary_filters_and_counts_stay_fast_from_the_index(projects, images, pid, monkeypatch):
    count = 5000
    ids = fake_images(projects, pid, count)
    folder = projects.path_of(pid) / "labels"
    folder.mkdir()
    index = LabelIndex()
    for position, key in enumerate(ids[: count // 2]):
        item = LabelFile(key).with_record(LabelRecord(key, 1)).to_json()
        class_id = f"c00{position % 2 + 1}"
        item["image_classes"] = [{"class": class_id, "source": "human", "at": "t"}]
        path = folder / f"{key}.json"
        path.write_text(json.dumps(item), encoding="utf-8")
        info = path.stat()
        index.put(LabelEntry(key, 1, class_id, "human"), (info.st_mtime_ns, info.st_size))
    # The index of a server that ran before (building it by reading the files is covered with few files above;
    # reading thousands of cold files depends on the disk and the antivirus, so it is not timed here).
    save_cache(index, projects.path_of(pid) / "labels.index.json")
    reads = []
    original = Labels._entry_of
    monkeypatch.setattr(
        Labels,
        "_entry_of",
        staticmethod(lambda annotation_type, path: reads.append(path) or original(annotation_type, path)),
    )
    restarted = Labels(projects, images)
    started = time.perf_counter()
    for _ in range(20):
        summary = restarted.summary(pid)
        total, page = restarted.list_images(pid, "unlabeled", 0, 200)
        restarted.count_class(pid, "c001")
        restarted.support(pid)
    elapsed = time.perf_counter() - started
    assert reads == []  # not one label file was opened after the restart
    assert summary.per_class == {"c001": count // 4, "c002": count // 4}
    assert total == count // 2 and len(page) == 200
    assert elapsed < 5  # 20 rounds of four calls over 5,000 labels; a loose bound, normally ~0.2 s


def test_discard_reports_a_label_file_that_another_program_keeps_open(labels, pid, ids, monkeypatch):
    labels.set_class(pid, ids[0], "c001", 0)

    def locked(self, missing_ok=False):
        raise PermissionError("in use")

    monkeypatch.setattr(Path, "unlink", locked)
    with pytest.raises(WriteFailed):
        labels.discard(pid, [ids[0]])


def test_import_class_sets_a_human_label_via_import_and_keeps_a_different_one(labels, pid, ids):
    first = labels.import_class(pid, ids[0], "c001", replace_existing=False)
    assert (first.outcome, first.previous) == ("set", None)
    item = labels.get(pid, ids[0]).class_label
    assert (item.class_id, item.source, item.via) == ("c001", "human", "import")
    assert labels.get(pid, ids[0]).rev == 1
    same = labels.import_class(pid, ids[0], "c001", replace_existing=True)
    assert (same.outcome, same.previous) == ("same", "c001") and labels.get(pid, ids[0]).rev == 1
    kept = labels.import_class(pid, ids[0], "c002", replace_existing=False)
    assert (kept.outcome, kept.previous) == ("kept", "c001")
    assert labels.get(pid, ids[0]).class_label.class_id == "c001" and labels.get(pid, ids[0]).rev == 1


def test_import_class_replaces_when_asked_and_checks_the_class_and_the_image(labels, pid, ids):
    labels.set_class(pid, ids[0], "c001", 0, CONFIRMED)
    replaced = labels.import_class(pid, ids[0], "c002", replace_existing=True)
    assert (replaced.outcome, replaced.previous) == ("replaced", "c001")
    item = labels.get(pid, ids[0]).class_label
    assert (item.class_id, item.source, item.via) == ("c002", "human", "import")
    with pytest.raises(ClassNotFound):
        labels.import_class(pid, ids[1], "c099", False)
    with pytest.raises(ImageNotFound):
        labels.import_class(pid, image_id(99), "c001", False)


def test_setting_the_same_class_again_neither_writes_nor_bumps_the_revision(labels, pid, ids):
    first = labels.set_class(pid, ids[0], "c001", 0)
    path = labels.path_of(pid, ids[0])
    before = path.stat().st_mtime_ns, path.read_bytes()
    again = labels.set_class(pid, ids[0], "c001", 1)
    assert again == first and again.rev == 1
    assert (path.stat().st_mtime_ns, path.read_bytes()) == before
    # a second tab that still has rev 1 can go on without a false conflict
    assert labels.set_class(pid, ids[0], "c001", 1).rev == 1
    assert labels.set_class(pid, ids[0], "c002", 1).rev == 2


def test_the_same_class_from_another_source_is_still_a_change(labels, pid, ids):
    labels.set_class(pid, ids[0], "c001", 0, ACCEPTED_BATCH)
    assert labels.set_class(pid, ids[0], "c001", 1, HUMAN).rev == 2


def test_a_stale_revision_still_conflicts_even_with_the_same_class(labels, pid, ids):
    labels.set_class(pid, ids[0], "c001", 0)
    labels.set_class(pid, ids[0], "c002", 1)
    with pytest.raises(LabelConflict):
        labels.set_class(pid, ids[0], "c002", 1)


RELEASED_KEYS = [
    "format_version",
    "image_id",
    "rev",
    "state",
    "image_classes",
    "objects",
    "suggestions",
    "rejected_suggestions",
    "updated",
]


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
    """Make ``detection`` available and let it take image classes, so the code of a second type runs."""
    monkeypatch.setattr(projects_module, "AVAILABLE_TYPES", ("classification", "detection"))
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


def test_a_write_keeps_the_released_shape_of_the_file(released_workspace):
    path = released_workspace / "projects" / "p0001" / "labels" / f"{image_id(2)}.json"
    with Workspace.open(released_workspace) as opened:
        projects = Projects(opened)
        Labels(projects, Images(projects)).set_class("p0001", image_id(2), "c001", 1)
    data = json.loads(path.read_text(encoding="utf-8"))
    # the class it replaced goes to an added key: the released versions read only the keys they know
    assert list(data) == [*RELEASED_KEYS, "history"] and data["format_version"] == 1 and data["rev"] == 2
    assert [item["class"] for item in data["history"]] == ["c002"]
    assert data["suggestions"][0]["class"] == "c001"  # kept


def test_each_type_has_its_own_block_and_revision(labels, projects, two_types):
    pid, ids = two_types
    labels.set_class(pid, ids[0], "c001", 0)
    box = labels.set_class(pid, ids[0], "c002", 0, annotation_type="detection")
    assert (box.rev, box.annotation_type, box.class_label.class_id) == (1, "detection", "c002")
    assert labels.set_class(pid, ids[0], "c003", 1).rev == 2  # no conflict with the detection write
    data = json.loads(labels.path_of(pid, ids[0]).read_text(encoding="utf-8"))
    assert data["format_version"] == 2 and data["rev"] == 2 and data["image_classes"][0]["class"] == "c003"
    assert data["types"]["detection"]["rev"] == 1
    assert data["types"]["detection"]["image_classes"][0]["class"] == "c002"
    assert labels.get(pid, ids[0], annotation_type="detection").rev == 1
    with pytest.raises(LabelConflict) as caught:
        labels.set_class(pid, ids[0], "c004", 0, annotation_type="detection")
    assert caught.value.params["current"]["type"] == "detection"


def test_a_class_of_another_type_is_refused(labels, two_types):
    pid, ids = two_types
    with pytest.raises(ClassNotFound):
        labels.set_class(pid, ids[0], "c002", 0)  # c002 is a detection class
    with pytest.raises(ClassNotFound):
        labels.bulk_set(pid, ids[:2], "c001", annotation_type="detection")


def test_counts_filters_and_support_are_per_type(labels, two_types):
    pid, ids = two_types
    labels.bulk_set(pid, ids[:3], "c001")
    labels.set_class(pid, ids[3], "c004", 0, annotation_type="detection")
    detection = labels.summary(pid, annotation_type="detection")
    assert (detection.labeled, detection.per_class) == (1, {"c002": 0, "c004": 1})
    assert labels.summary(pid).labeled == 3
    total, page = labels.list_images(pid, "labeled", 0, 10, annotation_type="detection")
    assert total == 1 and page[0][0].id == ids[3]
    assert list(labels.support(pid, annotation_type="detection")) == [ids[3]]
    assert labels.count_class(pid, "c004", "detection") == 1 and labels.count_class(pid, "c004") == 0
    assert labels.count_labeled(pid, "detection") == 1 and labels.count_labeled(pid, "classification") == 3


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


def test_discard_removes_the_file_of_every_type(labels, images, two_types):
    pid, ids = two_types
    labels.set_class(pid, ids[0], "c001", 0)
    labels.set_class(pid, ids[0], "c002", 0, annotation_type="detection")
    labels.summary(pid, annotation_type="detection")
    images.remove(pid, [ids[0]])
    assert not labels.path_of(pid, ids[0]).exists()
    assert labels.summary(pid).labeled == 0 and labels.summary(pid, annotation_type="detection").labeled == 0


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


def test_a_type_the_project_does_not_have_is_refused(labels, pid, ids):
    for call in (
        lambda: labels.get(pid, ids[0], annotation_type="detection"),
        lambda: labels.clear(pid, ids[0], 0, annotation_type="detection"),
        lambda: labels.summary(pid, annotation_type="detection"),
        lambda: labels.list_images(pid, "all", 0, 10, annotation_type="detection"),
        lambda: labels.support(pid, annotation_type="detection"),
    ):
        with pytest.raises(TypeNotFound):
            call()


def test_a_type_without_image_classes_takes_no_class(labels, projects, classes, monkeypatch):
    monkeypatch.setattr(projects_module, "AVAILABLE_TYPES", ("classification", "detection"))
    pid = projects.create("Boxes", types=["detection"]).id
    box = classes.add(pid, "Box", annotation_type="detection")
    ids = fake_images(projects, pid, 2)
    with pytest.raises(TypeNotAvailable):
        labels.set_class(pid, ids[0], box.id, 0, annotation_type="detection")
    with pytest.raises(TypeNotAvailable):
        labels.bulk_set(pid, ids, box.id, annotation_type="detection")
    with pytest.raises(TypeNotFound):
        labels.get(pid, ids[0])  # this project has no classification type
    with pytest.raises(TypeNotAvailable):
        ensure_image_class_type("segmentation")
    assert cache_name("classification") == "labels.index.json"
    assert cache_name("anomaly") == "labels.anomaly.index.json"


def test_label_files_round_trip_and_bad_type_blocks_are_damaged(labels, pid, ids):
    box = {"id": "o1", "kind": "box", "class": "c009"}
    record = LabelRecord(ids[0], 3, objects=(box,), annotation_type="x")
    stored = LabelFile(ids[0]).with_record(record)
    data = stored.to_json()
    assert data["format_version"] == 2 and data["rev"] == 0 and data["types"]["x"]["state"] == "labeled"
    assert LabelFile.from_json(ids[0], data).record("x") == record
    assert record.entry().objects == 1 and record.entry().labeled
    for bad in ({"classification": data["types"]["x"]}, ["x"]):
        path = labels.path_of(pid, ids[0])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({**data, "types": bad}), encoding="utf-8")
        with pytest.raises(DamagedFile):
            labels.get(pid, ids[0])


def test_clearing_a_type_with_no_block_writes_nothing(labels, two_types):
    pid, ids = two_types
    labels.set_class(pid, ids[0], "c001", 0)
    before = labels.path_of(pid, ids[0]).read_text(encoding="utf-8")
    assert labels.clear(pid, ids[0], 0, annotation_type="detection").rev == 0
    assert labels.path_of(pid, ids[0]).read_text(encoding="utf-8") == before


def reference_file(labels, pid, image):
    return json.loads(labels.path_of(pid, image).read_text(encoding="utf-8"))


def test_a_reference_is_kept_apart_and_the_image_stays_unlabeled(labels, pid, ids):
    result = labels.import_reference(pid, ids[0], "c002", "measure_some")
    assert result.outcome == "set"
    record = labels.get(pid, ids[0])
    assert (record.state, record.rev, record.image_classes) == ("unlabeled", 0, ())
    assert record.reference.class_id == "c002" and record.reference.via == "measure_some"
    data = reference_file(labels, pid, ids[0])
    assert data["format_version"] == 2 and data["image_classes"] == []
    assert data["reference"].keys() == {"class", "source", "at", "via"}
    assert data["reference"]["source"] == "import"
    assert labels.support(pid) == {}
    assert labels.import_reference(pid, ids[0], "c002", "measure_some").outcome == "same"
    assert labels.import_reference(pid, ids[0], "c001", "measure_all").outcome == "replaced"
    assert labels.get(pid, ids[0]).reference.class_id == "c001"


def test_a_file_without_a_reference_keeps_the_bytes_of_the_released_versions(labels, pid, ids):
    labels.set_class(pid, ids[0], "c001", 0)
    data = reference_file(labels, pid, ids[0])
    assert data["format_version"] == 1 and "reference" not in data


def test_a_person_labelling_an_image_with_a_reference_takes_it_out_of_the_evaluation(labels, pid, ids):
    for image, reference in zip(ids[:4], ("c001", "c001", "c002", "c002"), strict=True):
        labels.import_reference(pid, image, reference, "measure_all")
    summary = labels.summary(pid).reference
    assert (summary.total, summary.seen, summary.paired, summary.agree) == (4, 0, 0, 0)
    assert summary.per_class == {"c001": 2, "c002": 2}
    labels.set_class(pid, ids[0], "c001", 0)  # agrees
    labels.set_class(pid, ids[2], "c001", 0)  # disagrees
    summary = labels.summary(pid).reference
    assert (summary.total, summary.seen, summary.paired, summary.agree) == (2, 2, 2, 1)
    assert summary.per_class == {"c001": 1, "c002": 1}
    record = labels.get(pid, ids[0])
    assert record.reference.seen_at is not None and record.class_label.class_id == "c001"
    roles = {
        role: labels.list_images(pid, "all", 0, 10, role=role)[0]
        for role in ("reference", "support", "unlabeled")
    }
    assert roles == {"reference": 2, "support": 2, "unlabeled": 2}
    labels.clear(pid, ids[0], 1)  # the image stays seen: it does not come back to the evaluation
    assert labels.summary(pid).reference.total == 2
    assert labels.list_images(pid, "all", 0, 10, role="reference")[0] == 2


def test_a_reference_of_an_image_a_person_already_labelled_counts_as_seen(labels, pid, ids):
    labels.set_class(pid, ids[0], "c001", 0)
    labels.import_reference(pid, ids[0], "c002", "measure_all")
    summary = labels.summary(pid).reference
    assert (summary.total, summary.seen, summary.paired, summary.agree) == (0, 1, 1, 0)


def test_an_image_taught_by_an_import_gets_no_reference(labels, pid, ids):
    labels.import_class(pid, ids[0], "c001", False)
    assert labels.import_reference(pid, ids[0], "c001", "measure_all").outcome == "same"
    assert labels.get(pid, ids[0]).reference is None
    labels.import_reference(pid, ids[1], "c001", "measure_some")
    labels.import_class(pid, ids[1], "c001", False)  # teaching with the own label of the dataset moves it
    record = labels.get(pid, ids[1])
    assert record.reference is None and record.class_label.via == "import"


def test_promoting_moves_the_reference_into_the_label_and_refuses_the_rest(labels, pid, ids):
    labels.import_reference(pid, ids[0], "c002", "measure_all")
    labels.import_reference(pid, ids[1], "c001", "measure_all")
    labels.set_class(pid, ids[1], "c002", 0)  # a person decided: promoting must not replace it
    report = labels.promote_reference(pid, [ids[0], ids[0], ids[1], ids[2]])
    assert report.updated == (ids[0],)
    assert [(item.image_id, item.code) for item in report.failed] == [
        (ids[1], "no_reference"),
        (ids[2], "no_reference"),
    ]
    record = labels.get(pid, ids[0])
    assert record.reference is None and record.rev == 1
    label = record.class_label
    assert (label.class_id, label.source, label.via) == ("c002", "human", "import")
    assert labels.get(pid, ids[1]).class_label.class_id == "c002"
    assert labels.summary(pid).reference.total == 0


def test_the_index_keeps_the_reference_after_a_restart(tmp_path):
    root = tmp_path / "ws"
    with Workspace.open(root) as workspace:
        projects = Projects(workspace)
        store = Labels(projects, Images(projects))
        created = projects.create("P")
        Classes(projects, store.count_class).add(created.id, "A")
        found = fake_images(projects, created.id, 2)
        store.import_reference(created.id, found[0], "c001", "measure_all")
        store.flush()
    with Workspace.open(root) as workspace:
        projects = Projects(workspace)
        store = Labels(projects, Images(projects))
        summary = store.summary(created.id).reference
        assert (summary.total, summary.per_class) == (1, {"c001": 1})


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


def test_a_guess_is_never_a_label_and_leaves_the_support_alone(labels, pid, ids):
    labels.set_class(pid, ids[0], "c001", 0, CONFIRMED)
    labels.suggest_many(pid, [(ids[i], guess("c001")) for i in range(1, 6)])
    assert labels.support(pid) == {ids[0]: "c001"} and labels.summary(pid).labeled == 1


def test_guesses_for_unknown_images_or_classes_are_refused_or_skipped(labels, pid, ids):
    assert labels.suggest_many(pid, [(image_id(99), guess("c001"))]) == 0
    with pytest.raises(ClassNotFound):
        labels.suggest_many(pid, [(ids[0], guess("c099"))])
    with pytest.raises(TypeNotFound):
        labels.suggest_many(pid, [(ids[0], guess("c001"))], annotation_type="nothing")


def test_the_list_filters_by_the_level_of_the_guess_among_the_unlabelled(labels, pid, ids):
    levels = ["likely", "uncertain", "dont_know", "likely", "uncertain", "likely"]
    labels.suggest_many(pid, [(ids[i], guess("c001", level)) for i, level in enumerate(levels)])
    labels.set_class(pid, ids[0], "c002", 0)  # a person labelled a "likely" one: it leaves the filter
    total, page = labels.list_images(pid, "all", 0, 10, level="likely")
    assert total == 2 and [item.id for item, _ in page] == [ids[3], ids[5]]
    assert labels.list_images(pid, "all", 0, 10, level="dont_know")[0] == 1
    assert labels.list_images(pid, "all", 0, 10, level="uncertain")[0] == 2


def test_the_review_list_holds_only_pending_images_in_review_order(labels, pid, ids):
    levels = ["likely", "uncertain", "dont_know", "likely", "uncertain"]
    labels.suggest_many(pid, [(ids[i], guess("c001", level)) for i, level in enumerate(levels)])
    labels.set_class(pid, ids[1], "c002", 0)  # validated: it leaves the list at once
    total, page = labels.list_images(pid, "all", 0, 10, suggested=True, review_order=True)
    assert total == 4 and [item.id for item, _ in page] == [ids[4], ids[2], ids[0], ids[3]]
    total, page = labels.list_images(pid, "all", 0, 10, suggested=True, level=["likely", "dont_know"])
    assert total == 3 and [item.id for item, _ in page] == [ids[0], ids[2], ids[3]]
    # pages never repeat an image
    first = labels.list_images(pid, "all", 0, 2, suggested=True, review_order=True)[1]
    second = labels.list_images(pid, "all", 2, 2, suggested=True, review_order=True)[1]
    assert [item.id for item, _ in first + second] == [ids[4], ids[2], ids[0], ids[3]]


def test_an_image_kept_to_measure_is_held_back_from_the_review_unless_asked(labels, pid, ids):
    labels.import_reference(pid, ids[0], "c001", "measure_some")
    labels.suggest_many(pid, [(ids[0], guess("c001")), (ids[1], guess("c002"))])
    assert labels.list_images(pid, "all", 0, 10, suggested=True)[0] == 1
    assert labels.list_images(pid, "all", 0, 10, level="likely")[0] == 1
    total, page = labels.list_images(pid, "all", 0, 10, suggested=True, include_reference=True)
    assert total == 2 and page[0][0].id == ids[0]
    counts = labels.review_summary(pid)
    assert (counts.to_review, counts.held_back, counts.to_label, counts.kept) == (1, 1, 4, 1)
    to_label = labels.list_images(pid, "all", 0, 10, suggested=False)
    assert to_label[0] == 4 and ids[0] not in [item.id for item, _ in to_label[1]]  # not work to do
    assert labels.list_images(pid, "all", 0, 10, suggested=False, include_reference=True)[0] == 4
    assert labels.review_summary(pid, include_reference=True).to_review == 2


def test_the_review_summary_counts_a_scope_and_its_buckets_add_up(labels, pid, ids):
    labels.set_class(pid, ids[0], "c001", 0)
    labels.suggest_many(pid, [(ids[1], guess("c001", "uncertain")), (ids[2], guess("c002", "dont_know"))])
    whole = labels.review_summary(pid)
    assert (whole.total, whole.labeled, whole.to_review, whole.to_label) == (6, 1, 2, 3)
    assert (whole.uncertain, whole.dont_know, whole.likely) == (1, 1, 0)
    scoped = labels.review_summary(pid, only=[ids[0], ids[1], image_id(99)])
    assert (scoped.total, scoped.labeled, scoped.to_review, scoped.to_label) == (2, 1, 1, 0)
    with pytest.raises(TypeNotFound):
        labels.review_summary(pid, annotation_type="nothing")


def test_count_for_adds_labels_references_and_suggestions_of_the_images_asked(labels, pid, ids):
    labels.set_class(pid, ids[0], "c001", 0)
    labels.set_class(pid, ids[1], "c002", 0)
    labels.import_reference(pid, ids[2], "c001", "measure_all")
    labels.suggest(pid, ids[3], "c001", 0.9, 1, "r1")
    everything = labels.count_for(pid, ids)
    assert (everything.labels, everything.references, everything.suggestions) == (2, 1, 1)
    some = labels.count_for(pid, [ids[0], ids[2], image_id(99)])  # an id the project does not have is ignored
    assert (some.labels, some.references, some.suggestions) == (1, 1, 0)
    assert labels.count_for(pid, []) == labels_module.LabelCounts(0, 0, 0)
    with pytest.raises(ProjectNotFound):
        labels.count_for("p9999", ids)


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


def test_boxes_have_their_own_revision_and_never_touch_the_class(labels, boxes_project):
    pid, ids = boxes_project
    labels.set_class(pid, ids[0], "c001", 0)
    saved = labels.set_boxes(pid, ids[0], [box("c002", [0.1, 0.1, 0.5, 0.5])], 0)
    assert (saved.rev, saved.state, saved.annotation_type) == (1, "labeled", "detection")
    assert saved.objects[0]["id"] == "o1" and saved.objects[0]["source"] == "human"
    assert labels.set_class(pid, ids[0], "c001", 1).rev == 1  # same class: no write, no conflict
    with pytest.raises(LabelConflict) as caught:
        labels.set_boxes(pid, ids[0], [], 0)
    assert caught.value.params["current"]["type"] == "detection"
    assert caught.value.params["current"]["objects"][0]["class"] == "c002"
    data = json.loads(labels.path_of(pid, ids[0]).read_text(encoding="utf-8"))
    assert data["format_version"] == 2 and data["image_classes"][0]["class"] == "c001"
    block = data["types"]["detection"]
    assert block["rev"] == 1 and block["objects"][0]["bbox"] == [0.1, 0.1, 0.5, 0.5]
    assert "complete" not in block and "absent" not in block
    assert labels.get(pid, ids[0]).rev == 1  # the class keeps its revision


def test_complete_and_absent_are_stored_in_the_block_and_counted(labels, boxes_project):
    pid, ids = boxes_project
    labels.set_boxes(pid, ids[0], [box("c002", [0.1, 0.1, 0.5, 0.5])], 0, complete=True)
    labels.set_boxes(pid, ids[1], [], 0, complete=True)
    absent = labels.set_boxes(pid, ids[2], [], 0, absent=["c003", "c003"])
    assert absent.absent == ("c003",) and absent.state == "labeled"
    block = json.loads(labels.path_of(pid, ids[1]).read_text(encoding="utf-8"))["types"]["detection"]
    assert block["complete"] is True and block["objects"] == [] and block["state"] == "labeled"
    summary = labels.summary(pid, annotation_type="detection")
    assert (summary.labeled, summary.unlabeled, summary.complete) == (3, 1, 2)
    assert labels.get(pid, ids[2], annotation_type="detection").absent == ("c003",)
    with pytest.raises(AbsentHasBoxes) as caught:
        labels.set_boxes(pid, ids[0], [box("c002", [0.1, 0.1, 0.5, 0.5], "o1")], 1, absent=["c002"])
    assert caught.value.params == {"class": "c002"}


def test_counts_per_class_filters_and_class_use_read_the_boxes(labels, classes, boxes_project):
    pid, ids = boxes_project
    two = [box("c002", [0.1, 0.1, 0.5, 0.5]), box("c002", [0.5, 0.5, 0.4, 0.4])]
    labels.set_boxes(pid, ids[0], [*two, box("c003", [0.0, 0.0, 0.5, 0.5])], 0)
    labels.set_boxes(pid, ids[1], [box("c002", [0.2, 0.2, 0.5, 0.5])], 0)
    summary = labels.summary(pid, annotation_type="detection")
    assert summary.per_class == {"c002": 2, "c003": 1}
    assert summary.boxes_per_class == {"c002": 3, "c003": 1}
    assert labels.summary(pid).boxes_per_class == {"c001": 0}
    total, page = labels.list_images(pid, "all", 0, 10, "c003", annotation_type="detection")
    assert total == 1 and page[0][0].id == ids[0] and page[0][1].boxes == (("c002", 2), ("c003", 1))
    total, _ = labels.list_images(pid, "labeled", 0, 10, annotation_type="detection")
    assert total == 2
    assert labels.count_class(pid, "c002", "detection") == 2
    with pytest.raises(ClassInUse):
        classes.delete(pid, "c003", annotation_type="detection")
    assert labels.support(pid, annotation_type="detection") == {}  # boxes never enter the class support


def test_saving_the_same_boxes_writes_nothing_and_clear_removes_them(labels, boxes_project):
    pid, ids = boxes_project
    first = labels.set_boxes(pid, ids[0], [box("c002", [0.1, 0.1, 0.5, 0.5])], 0, complete=True)
    again = labels.set_boxes(pid, ids[0], [box("c002", [0.1, 0.1, 0.5, 0.5], "o1")], 1, complete=True)
    assert again == first
    cleared = labels.clear(pid, ids[0], 1, annotation_type="detection")
    assert (cleared.rev, cleared.objects, cleared.complete, cleared.state) == (2, (), False, "unlabeled")


def test_set_boxes_checks_the_type_the_classes_and_the_image(labels, boxes_project, pid, ids):
    bpid, bids = boxes_project
    with pytest.raises(TypeNotAvailable):
        labels.set_boxes(bpid, bids[0], [], 0, annotation_type="classification")
    with pytest.raises(ClassNotFound):
        labels.set_boxes(bpid, bids[0], [box("c001", [0.1, 0.1, 0.5, 0.5])], 0)  # a classification class
    with pytest.raises(ClassNotFound):
        labels.set_boxes(bpid, bids[0], [], 0, absent=["c099"])
    with pytest.raises(InvalidProvenance):
        labels.set_boxes(bpid, bids[0], [box("c002", [0.1, 0.1, 0.5, 0.5], source="model")], 0)
    with pytest.raises(ImageNotFound):
        labels.set_boxes(bpid, "f" * 16, [], 0)
    with pytest.raises(BoxDegenerate):
        labels.set_boxes(bpid, bids[0], [box("c002", [0.1, 0.1, 0.1, 0.5])], 0)  # under 1 px of 4 px
    with pytest.raises(BoxOutside):
        labels.set_boxes(bpid, bids[0], [box("c002", [1.5, 0.1, 0.5, 0.5])], 0)
    with pytest.raises(TypeNotFound):
        labels.set_boxes(pid, ids[0], [], 0)  # the project of the fixture has no detection
    assert not labels.path_of(bpid, bids[0]).exists()


def test_a_released_workspace_takes_boxes_and_keeps_its_class_labels(released_workspace):
    folder = released_workspace / "projects" / "p0001"
    path = folder / "labels" / f"{image_id(2)}.json"
    before = json.loads(path.read_text(encoding="utf-8"))
    with Workspace.open(released_workspace) as opened:
        projects = Projects(opened)
        labels = Labels(projects, Images(projects))
        projects.add_type("p0001", "detection")
        scratch = Classes(projects, labels.count_class).add("p0001", "Scratch", annotation_type="detection")
        labels.set_boxes("p0001", image_id(2), [box(scratch.id, [0.0, 0.0, 0.5, 0.5])], 0)
        assert labels.summary("p0001").per_class == {"c001": 1, "c002": 2}
        assert labels.summary("p0001", annotation_type="detection").boxes_per_class == {scratch.id: 1}
    after = json.loads(path.read_text(encoding="utf-8"))
    assert after["format_version"] == 2
    kept = [key for key in RELEASED_KEYS if key != "format_version"]
    assert {key: after[key] for key in kept} == {key: before[key] for key in kept}


def test_marks_filter_complete_with_boxes_and_empty_images(labels, boxes_project):
    pid, ids = boxes_project
    labels.set_boxes(pid, ids[0], [box("c002", [0.1, 0.1, 0.5, 0.5])], 0, complete=True)
    labels.set_boxes(pid, ids[1], [box("c002", [0.1, 0.1, 0.5, 0.5])], 0)
    labels.set_boxes(pid, ids[2], [], 0, complete=True)
    labels.set_boxes(pid, ids[3], [], 0, absent=["c003"])
    found = {}
    for marks in ("complete", "boxes", "empty"):
        total, page = labels.list_images(pid, "all", 0, 10, annotation_type="detection", marks=marks)
        found[marks] = (total, [item.id for item, _ in page])
    assert found["complete"] == (2, [ids[0], ids[2]])
    assert found["boxes"] == (2, [ids[0], ids[1]])
    assert found["empty"] == (1, [ids[3]])  # absent is not complete


def test_the_box_dataset_reads_the_support_and_refuses_a_type_of_classes(labels, boxes_project):
    pid, ids = boxes_project
    labels.set_boxes(
        pid, ids[0], [box("c002", [0.1, 0.1, 0.5, 0.5]), box("c003", [0.5, 0.5, 0.4, 0.4])], 0, complete=True
    )
    labels.set_boxes(
        pid, ids[1], [box("c002", [0.1, 0.1, 0.5, 0.5], source=ACCEPTED_BATCH)], 0, complete=True
    )
    labels.set_boxes(pid, ids[2], [box("c002", [0.1, 0.1, 0.5, 0.5])], 0)  # In progress: never listed
    view = labels.box_dataset(pid)
    assert [line["image_id"] for line in view] == [
        ids[0]
    ]  # the bulk-accepted image teaches nothing by default
    assert [item["class"] for item in view[0]["objects"]] == ["c002", "c003"]
    opted = labels.box_dataset(pid, include_batch_accepted=True)
    assert [line["complete"] for line in opted] == [True, True]
    with pytest.raises(TypeNotAvailable):
        labels.box_dataset(pid, annotation_type="classification")


def test_imported_boxes_are_human_via_import_and_leave_the_class_alone(labels, boxes_project):
    pid, ids = boxes_project
    labels.set_class(pid, ids[0], "c001", 0)
    done = labels.import_boxes(pid, ids[0], [box("c002", [0.1, 0.1, 0.5, 0.5])], True, False)
    assert (done.outcome, done.previous, done.boxes) == ("set", 0, 1)
    saved = labels.get(pid, ids[0], annotation_type="detection")
    assert saved.rev == 1 and saved.complete and saved.objects[0]["source"] == "human"
    assert saved.objects[0]["via"] == "import" and saved.objects[0]["id"] == "o1"
    assert labels.get(pid, ids[0]).rev == 1  # the class keeps its revision
    again = labels.import_boxes(pid, ids[0], [box("c002", [0.1, 0.1, 0.5, 0.5])], True, False)
    assert again.outcome == "same" and labels.get(pid, ids[0], annotation_type="detection").rev == 1


def test_imported_boxes_keep_or_replace_what_the_image_has(labels, boxes_project):
    pid, ids = boxes_project
    labels.set_boxes(pid, ids[0], [box("c002", [0.0, 0.0, 0.5, 0.5])], 0, absent=["c003"])
    other = [box("c003", [0.2, 0.2, 0.5, 0.5])]
    kept = labels.import_boxes(pid, ids[0], other, False, False)
    assert (kept.outcome, kept.previous, kept.boxes) == ("kept", 1, 1)
    assert labels.get(pid, ids[0], annotation_type="detection").objects[0]["class"] == "c002"
    replaced = labels.import_boxes(pid, ids[0], other, False, True)
    assert replaced.outcome == "replaced"
    now = labels.get(pid, ids[0], annotation_type="detection")
    assert [item["class"] for item in now.objects] == ["c003"] and now.absent == () and now.rev == 2
    empty = labels.import_boxes(pid, ids[1], [], True, False)  # explicitly empty: complete, no boxes
    assert empty.outcome == "set" and labels.get(pid, ids[1], annotation_type="detection").complete


def test_a_box_reference_is_kept_apart_and_a_person_who_saves_boxes_sees_it(labels, boxes_project):
    pid, ids = boxes_project
    mine = [box("c002", [0.1, 0.1, 0.5, 0.5])]
    first = labels.import_box_reference(pid, ids[0], mine, False, "measure_all")
    assert (first.outcome, first.previous, first.boxes) == ("set", 0, 1)
    record = labels.get(pid, ids[0], annotation_type="detection")
    assert record.rev == 0 and record.objects == () and record.state == "unlabeled"
    assert record.reference is not None and record.reference.class_id == ""
    assert record.reference.seen_at is None
    block = json.loads(labels.path_of(pid, ids[0]).read_text(encoding="utf-8"))["types"]["detection"]
    assert "class" not in block["reference"] and block["reference"]["objects"][0]["id"] == "r1"
    assert labels.reference_ids(pid, "detection") == {ids[0]}
    assert labels.box_dataset(pid) == []
    assert labels.import_box_reference(pid, ids[0], mine, False, "measure_all").outcome == "same"
    other = [box("c003", [0.1, 0.1, 0.5, 0.5])]
    changed = labels.import_box_reference(pid, ids[0], other, True, "measure_all")
    assert (changed.outcome, changed.previous) == ("replaced", 1)
    labels.set_boxes(pid, ids[0], [box("c002", [0.0, 0.0, 0.5, 0.5])], 0)
    seen = labels.get(pid, ids[0], annotation_type="detection").reference
    assert seen is not None and seen.seen_at is not None
    assert labels.reference_ids(pid, "detection") == set()


def test_a_box_reference_is_not_kept_for_an_image_taught_the_same_boxes(labels, boxes_project):
    pid, ids = boxes_project
    sample = [box("c002", [0.1, 0.1, 0.5, 0.5])]
    labels.import_boxes(pid, ids[0], sample, False, False)
    assert labels.import_box_reference(pid, ids[0], sample, False, "measure_some").outcome == "same"
    assert labels.get(pid, ids[0], annotation_type="detection").reference is None
    labels.set_boxes(pid, ids[1], [box("c002", [0.0, 0.0, 0.5, 0.5])], 0)  # a person drew this one
    labels.import_box_reference(pid, ids[1], sample, False, "measure_some")
    pair = labels.get(pid, ids[1], annotation_type="detection").reference
    assert pair is not None and pair.seen_at is not None
    taught = labels.import_boxes(
        pid, ids[1], sample, False, True
    )  # importing as examples drops the reference
    assert taught.outcome == "replaced"
    assert labels.get(pid, ids[1], annotation_type="detection").reference is None


def test_promoting_box_references_makes_them_examples_with_the_import_provenance(labels, boxes_project):
    pid, ids = boxes_project
    mine = [box("c002", [0.1, 0.1, 0.5, 0.5]), box("c003", [0.5, 0.5, 0.4, 0.4])]
    labels.import_box_reference(pid, ids[0], mine, True, "measure_all")
    labels.import_box_reference(pid, ids[1], mine, False, "measure_all")
    labels.set_boxes(pid, ids[1], [box("c002", [0.0, 0.0, 0.5, 0.5])], 0)  # a person drew this one
    report = labels.promote_reference(pid, [ids[0], ids[0], ids[1], ids[2]], annotation_type="detection")
    assert report.updated == (ids[0],) and report.boxes == 2
    assert [(item.image_id, item.code) for item in report.failed] == [
        (ids[1], "no_reference"),
        (ids[2], "no_reference"),
    ]
    record = labels.get(pid, ids[0], annotation_type="detection")
    assert record.reference is None and record.complete and record.rev == 1
    assert [(item["class"], item["source"], item["via"]) for item in record.objects] == [
        ("c002", "human", "import"),
        ("c003", "human", "import"),
    ]
    assert labels.reference_ids(pid, "detection") == set()
    assert [item["image_id"] for item in labels.box_dataset(pid)] == [ids[0]]  # ids[1] was drawn, In progress
    assert (
        labels.promote_reference(pid, [ids[0]], annotation_type="detection").failed[0].code == "no_reference"
    )


def test_promoting_references_checks_the_type(labels, boxes_project):
    pid, ids = boxes_project
    with pytest.raises(TypeNotFound):
        labels.promote_reference(pid, ids, annotation_type="anomaly")


def test_imported_boxes_check_the_type_the_classes_and_the_image(labels, boxes_project, pid, ids):
    bpid, bids = boxes_project
    far = [box("c001", [0.1, 0.1, 0.5, 0.5])]
    with pytest.raises(TypeNotAvailable):
        labels.import_boxes(bpid, bids[0], [], False, False, annotation_type="classification")
    with pytest.raises(ClassNotFound):
        labels.import_boxes(bpid, bids[0], far, False, False)  # a classification class
    with pytest.raises(ClassNotFound):
        labels.import_box_reference(bpid, bids[0], [box("c099", [0.1, 0.1, 0.5, 0.5])], False, "measure_all")
    with pytest.raises(ImageNotFound):
        labels.import_boxes(bpid, "f" * 16, [], False, False)
    with pytest.raises(ImageNotFound):
        labels.import_box_reference(bpid, "f" * 16, [], False, "measure_all")
    with pytest.raises(BoxOutside):
        labels.import_boxes(bpid, bids[0], [box("c002", [1.5, 0.1, 0.5, 0.5])], False, False)
    with pytest.raises(TypeNotFound):
        labels.import_boxes(pid, ids[0], [], False, False)
    assert not labels.path_of(bpid, bids[0]).exists()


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


def test_a_changed_suggestion_of_an_image_kept_to_measure_is_not_given_back(labels, pid, ids):
    labels.import_reference(pid, ids[0], "c001", "measure_all")
    labels.suggest_many(pid, [(ids[0], {**guess("c002", model=2), "run": "j0007"})])
    with pytest.raises(SuggestionChanged) as raised:
        labels.review(pid, ids[0], 0, [ReviewOp("s1", "accept")], run="j0001")
    assert raised.value.params["suggestion"] is None and labels.get(pid, ids[0]).rev == 0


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


def test_correcting_to_the_class_the_model_guessed_is_an_accept(labels, pid, ids):
    labels.suggest_many(pid, [(ids[0], guess("c002"))])
    record = labels.review(pid, ids[0], 0, [ReviewOp("s1", "correct", "c002")])
    assert record.image_classes[0].class_id == "c002" and record.image_classes[0].source == CONFIRMED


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


def test_reviewing_an_image_kept_to_measure_takes_it_out_and_undo_keeps_it_out(labels, pid, ids):
    labels.import_reference(pid, ids[0], "c001", "measure_some")
    labels.suggest_many(pid, [(ids[0], guess("c001"))])
    accepted = labels.review(pid, ids[0], 0, [ReviewOp("s1", "accept")])
    assert accepted.reference.seen_at is not None
    undone = labels.undo_review(pid, ids[0], accepted.rev)
    assert undone.reference.seen_at is not None and undone.class_label is None
    assert labels.review_summary(pid).held_back == 0


def test_every_write_says_how_it_was_made(labels, pid, ids):
    assert labels.set_class(pid, ids[0], "c001", 0, how="key").updated["via"] == "key"
    assert labels.set_class(pid, ids[0], "c002", 1, how="click").updated["via"] == "click"
    assert labels.clear(pid, ids[0], 2, how="key").updated["via"] == "key"
    labels.bulk_set(pid, [ids[1]], "c001")
    assert labels.get(pid, ids[1]).updated["via"] == "batch"
    labels.import_class(pid, ids[2], "c002", replace_existing=False)
    assert labels.get(pid, ids[2]).updated["via"] == "import"
    labels.import_reference(pid, ids[3], "c001", "measure_some")
    labels.promote_reference(pid, [ids[3]])
    assert labels.get(pid, ids[3]).updated["via"] == "import"
    history = labels.get(pid, ids[0]).history
    assert [item["replaced_via"] for item in history] == ["click", "key"]
    assert "via" not in labels.set_class(pid, ids[4], "c001", 0).updated  # not known: not invented


def box_answer(*boxes, model=2, run="j9"):
    return {"boxes": [dict(item) for item in boxes], "model": model, "run": run}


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


def test_a_box_drawn_beside_a_pending_suggestion_never_makes_the_image_labeled(labels, boxes_project):
    """Issue #646: a box drawn on an image in review made it labeled while its suggestion waited."""
    pid, ids = boxes_project
    labels.suggest_boxes_many(pid, [(ids[0], box_answer(LIKELY_BOX, UNSURE_BOX))])
    labels.set_boxes(pid, ids[0], [box("c002", [0.5, 0.0, 0.5, 0.5])], 0)
    summary = labels.summary(pid, annotation_type="detection")
    assert (summary.labeled, summary.unlabeled) == (0, summary.total_images)
    assert summary.per_class["c002"] == 1  # the drawn box still counts for its class
    accepted = labels.review(pid, ids[0], 1, [ReviewOp("s2", "accept")], annotation_type="detection")
    assert labels.summary(pid, annotation_type="detection").labeled == 0  # one suggestion still waits
    labels.review(pid, ids[0], accepted.rev, [ReviewOp("s1", "reject")], annotation_type="detection")
    assert labels.summary(pid, annotation_type="detection").labeled == 1  # every suggestion answered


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


def test_the_reference_of_boxes_counts_the_images_that_keep_a_box_of_each_class(labels, boxes_project):
    pid, ids = boxes_project
    labels.import_box_reference(pid, ids[0], [box("c002", [0.1, 0.1, 0.5, 0.5])] * 2, False, "measure_all")
    labels.import_box_reference(pid, ids[1], [box("c003", [0.1, 0.1, 0.5, 0.5])], False, "measure_all")
    reference = labels.summary(pid, annotation_type="detection").reference
    assert reference.total == 2 and reference.per_class == {"c002": 1, "c003": 1}
    labels.set_boxes(pid, ids[1], [box("c003", [0.0, 0.0, 0.5, 0.5])], 0)  # a person labelled it: it left
    assert labels.summary(pid, annotation_type="detection").reference.per_class == {"c002": 1, "c003": 0}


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
        labels.import_box_reference(pid, image_id, [box("c002", [0.1, 0.1, 0.5, 0.5])], True, "measure_all")
        labels.suggest_boxes_many(pid, [(image_id, box_answer(LIKELY_BOX))])
    kept = labels.review(pid, ids[0], 0, [ReviewOp("s1", "reject")], annotation_type="detection")
    assert kept.reference is not None and kept.reference.seen_at is None
    seen = labels.review(pid, ids[1], 0, [ReviewOp("s1", "accept")], annotation_type="detection")
    assert seen.reference is not None and seen.reference.seen_at is not None


def test_several_classes_are_a_union_and_an_unknown_one_matches_nothing(labels, pid, ids):
    labels.set_class(pid, ids[0], "c001", 0)
    labels.set_class(pid, ids[2], "c002", 0)
    labels.set_class(pid, ids[3], "c001", 0)
    total, page = labels.list_images(pid, "all", 0, 10, ["c001", "c002"])
    assert total == 3 and [item.id for item, _ in page] == [ids[0], ids[2], ids[3]]
    assert labels.list_images(pid, "all", 0, 10, ["c002", "c099"])[0] == 1
    assert labels.list_images(pid, "all", 0, 10, ["c099"]) == (0, [])
    assert labels.list_images(pid, "all", 0, 10, ["c001", "c001"])[0] == 2  # a repeated id counts once
    assert labels.list_images(pid, "all", 0, 10, [])[0] == 6  # no id is no filter


def test_an_image_with_boxes_of_two_classes_is_listed_once(labels, boxes_project):
    pid, ids = boxes_project
    labels.set_boxes(
        pid,
        ids[0],
        [
            box("c002", [0, 0, 0.5, 0.5]),
            box("c003", [0.5, 0.5, 0.5, 0.5]),
            box("c002", [0.25, 0.25, 0.5, 0.5]),
        ],
        0,
    )
    labels.set_boxes(pid, ids[1], [box("c003", [0, 0, 0.5, 0.5])], 0)
    total, page = labels.list_images(pid, "all", 0, 10, ["c002", "c003"], annotation_type="detection")
    assert total == 2 and [item.id for item, _ in page] == [ids[0], ids[1]]
    assert labels.list_images(pid, "all", 0, 10, "c002", annotation_type="detection")[0] == 1


def test_the_class_filter_composes_with_suggested_level_and_scope(labels, pid, ids):
    levels = [("c001", "likely"), ("c002", "uncertain"), ("c001", "uncertain"), ("c002", "likely")]
    labels.suggest_many(pid, [(ids[i], guess(class_id, level)) for i, (class_id, level) in enumerate(levels)])
    total, page = labels.list_images(pid, "all", 0, 10, "c001", suggested=True)
    assert total == 2 and [item.id for item, _ in page] == [ids[0], ids[2]]
    total, page = labels.list_images(pid, "all", 0, 10, "c001", level="uncertain")
    assert total == 1 and page[0][0].id == ids[2]
    total, page = labels.list_images(pid, "all", 0, 10, ["c001", "c002"], suggested=True, review_order=True)
    assert [item.id for item, _ in page] == [ids[1], ids[2], ids[0], ids[3]]
    assert labels.list_images(pid, "all", 0, 10, "c001", suggested=True, only=[ids[1], ids[2]])[0] == 1
    labels.set_class(pid, ids[0], "c002", 0)  # labelled: it leaves the review and is of the class it got
    assert labels.list_images(pid, "all", 0, 10, "c001", suggested=True)[0] == 1
    assert labels.list_images(pid, "labeled", 0, 10, "c002")[0] == 1
    assert labels.list_images(pid, "labeled", 0, 10, "c001")[0] == 0
    assert (
        labels.list_images(pid, "all", 0, 10, "c001", suggested=False)[0] == 0
    )  # nothing to label has a class


def test_the_class_filter_never_reveals_the_class_of_an_image_kept_to_measure(labels, pid, ids):
    labels.import_reference(pid, ids[0], "c002", "measure_some")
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


def test_more_than_fifty_class_ids_are_refused(labels, pid, ids):
    many = [f"c{number:03d}" for number in range(51)]
    with pytest.raises(InvalidRequest):
        labels.list_images(pid, "all", 0, 10, many)
    with pytest.raises(InvalidRequest):
        labels.review_summary(pid, class_id=many)
    assert labels.list_images(pid, "all", 0, 10, many[:50]) == (0, [])


def test_the_most_useful_order_sorts_both_lists_and_keeps_the_held_images_last(labels, pid, ids):
    labels.import_reference(pid, ids[0], "c001", "measure_some")
    levels = ["likely", "uncertain", "dont_know", "likely", "uncertain"]
    labels.suggest_many(pid, [(ids[i], guess("c001", level)) for i, level in enumerate(levels)])
    order = [ids[0], ids[3], ids[1], ids[4]]  # the held image is first in the file: it still goes last
    total, page = labels.list_images(
        pid, "all", 0, 10, suggested=True, include_reference=True, useful_order=order
    )
    assert total == 5 and [item.id for item, _ in page] == [ids[3], ids[1], ids[4], ids[2], ids[0]]
    first = labels.list_images(pid, "all", 0, 2, suggested=True, useful_order=order)[1]
    second = labels.list_images(pid, "all", 2, 2, suggested=True, useful_order=order)[1]
    assert [item.id for item, _ in first + second] == [ids[3], ids[1], ids[4], ids[2]]
    to_label = labels.list_images(pid, "all", 0, 50, suggested=False, useful_order=[ids[-1], ids[0]])[1]
    assert [item.id for item, _ in to_label] == [ids[5]]  # the held image is not work to do
    assert labels.list_images(pid, "all", 0, 3, useful_order=[ids[2]])[1][0][0].id == ids[0]  # no suggested


def test_reserving_moves_the_class_into_the_reference_and_promoting_gives_it_back(labels, pid, ids):
    labels.set_class(pid, ids[0], "c001", 0)
    labels.set_class(pid, ids[1], "c002", 0)
    report = labels.reserve(pid, [ids[0], ids[0], ids[1], ids[2]])
    assert report.updated == (ids[0], ids[1])
    assert [(item.image_id, item.code) for item in report.failed] == [(ids[2], "not_reservable")]
    record = labels.get(pid, ids[0])
    assert record.class_label is None and record.rev == 2
    assert (record.reference.class_id, record.reference.via, record.reference.seen_at) == (
        "c001",
        "measure_hand",
        None,
    )
    summary = labels.summary(pid)
    assert (summary.reference.total, summary.reference.per_class["c001"], summary.labeled) == (2, 1, 0)
    assert labels.reserve(pid, [ids[0]]).failed[0].code == "not_reservable"  # already kept
    assert labels.promote_reference(pid, [ids[0]]).updated == (ids[0],)
    assert labels.get(pid, ids[0]).class_label.class_id == "c001"


def test_reserving_a_box_image_keeps_its_boxes_and_the_complete_mark_as_the_reference(labels, boxes_project):
    pid, ids = boxes_project
    labels.set_boxes(
        pid, ids[0], [box("c002", [0.1, 0.1, 0.5, 0.5]), box("c003", [0.5, 0.5, 0.4, 0.4])], 0, complete=True
    )
    labels.set_boxes(
        pid, ids[1], [], 0, complete=True
    )  # complete with no object: an empty image to measure on
    report = labels.reserve(pid, [ids[0], ids[1], ids[2]], annotation_type="detection")
    assert report.updated == (ids[0], ids[1]) and report.boxes == 2
    assert [item.code for item in report.failed] == ["not_reservable"]
    record = labels.get(pid, ids[0], annotation_type="detection")
    assert record.objects == () and not record.complete and record.state == "unlabeled"
    assert [item["class"] for item in record.reference.objects] == ["c002", "c003"]
    assert record.reference.complete and record.reference.seen_at is None
    assert labels.reference_ids(pid, "detection") == {ids[0], ids[1]}
    assert labels.box_dataset(pid) == []  # a reserved image never teaches
    assert labels.promote_reference(pid, [ids[0]], annotation_type="detection").boxes == 2
    assert labels.get(pid, ids[0], annotation_type="detection").complete


def test_reserving_checks_the_type(labels, boxes_project):
    pid, ids = boxes_project
    with pytest.raises(TypeNotFound):
        labels.reserve(pid, ids, annotation_type="anomaly")


def test_reserving_a_share_draws_inside_each_class_and_leaves_examples(labels, pid, ids):
    for position, image_id in enumerate(ids):
        labels.set_class(pid, image_id, "c001" if position < 4 else "c002", 0)
    report = labels.reserve_share(pid, 50)
    assert len(report.updated) == 3  # 2 of the 4 of c001, 1 of the 2 of c002
    summary = labels.summary(pid)
    assert (summary.reference.per_class["c001"], summary.reference.per_class["c002"]) == (2, 1)
    assert summary.per_class == {"c001": 2, "c002": 1}  # the rest keeps teaching
    assert len(labels.reserve_share(pid, 50).updated) == 1  # only the labelled left are drawn: c001 has two
    assert labels.reserve_share(pid, 50).updated == ()  # one example of each class always stays


def test_reserving_a_share_of_boxes_draws_for_the_rarest_class(labels, boxes_project):
    pid, ids = boxes_project
    for image_id in ids:
        labels.set_boxes(pid, image_id, [box("c002", [0.1, 0.1, 0.5, 0.5])], 0, complete=True)
    labels.set_boxes(
        pid, ids[0], [box("c002", [0.1, 0.1, 0.5, 0.5]), box("c003", [0.5, 0.5, 0.4, 0.4])], 1, complete=True
    )
    report = labels.reserve_share(pid, 50, annotation_type="detection")
    assert len(report.updated) == 2 and ids[0] not in report.updated  # it counts for c003, a class of one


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


def test_the_origins_of_a_type_that_labels_boxes_are_not_available(labels, boxes_project):
    bpid, _ = boxes_project
    with pytest.raises(TypeNotAvailable):
        labels.reviewed_origins(bpid, "detection")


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


def test_a_changed_mask_replaces_its_file_and_clear_removes_it(labels, shapes_project):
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
    assert mask_files_of(labels, pid, ids[0]) == [mask_name("o1", second)]
    cleared = labels.clear(pid, ids[0], 2, annotation_type=SEGMENTATION)
    assert (cleared.objects, cleared.state) == ((), "unlabeled")
    assert mask_files_of(labels, pid, ids[0]) == []


def test_a_removed_image_takes_its_masks(labels, shapes_project):
    pid, ids = shapes_project
    pixels = block_mask(0, 0, 10, 10)
    shapes = [ShapeInput(None, "c002", MASK, mask=pixels), ShapeInput(None, "c004", MASK, mask=pixels)]
    labels.set_shapes(pid, ids[1], shapes, 0, annotation_type=SEGMENTATION)
    assert mask_files_of(labels, pid, ids[1]) == [mask_name("o1", pixels), mask_name("o2", pixels)]
    labels.discard(pid, [ids[1]])
    assert not (labels.projects.path_of(pid) / "masks" / ids[1]).exists()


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
    assert mask_files_of(labels, pid, ids[0]) == []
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


def test_imported_shapes_teach_and_a_second_import_changes_nothing(labels, shapes_project):
    pid, ids = shapes_project
    pixels = block_mask(5, 5, 15, 25)
    shapes = [ShapeInput(None, "c002", MASK, mask=pixels), ShapeInput(None, "c003", POLYGON, points=TRIANGLE)]
    first = labels.import_shapes(pid, ids[0], shapes, True, False, annotation_type=SEGMENTATION)
    assert (first.outcome, first.previous, first.boxes) == ("set", 0, 2)
    label = labels.get(pid, ids[0], annotation_type=SEGMENTATION)
    assert label.complete and {item["via"] for item in label.objects} == {"import"}
    assert {item["source"] for item in label.objects} == {"human"}
    assert (
        labels.import_shapes(pid, ids[0], shapes, True, False, annotation_type=SEGMENTATION).outcome == "same"
    )
    other = [ShapeInput(None, "c002", MASK, mask=block_mask(0, 0, 5, 5))]
    assert (
        labels.import_shapes(pid, ids[0], other, True, False, annotation_type=SEGMENTATION).outcome == "kept"
    )
    replaced = labels.import_shapes(pid, ids[0], other, True, True, annotation_type=SEGMENTATION)
    assert (replaced.outcome, replaced.previous, replaced.boxes) == ("replaced", 2, 1)
    assert len(mask_files_of(labels, pid, ids[0])) == 1  # the file of the replaced mask is gone


def test_imported_shapes_kept_to_measure_stay_hidden_then_promote_and_reserve(labels, shapes_project):
    pid, ids = shapes_project
    pixels = block_mask(5, 5, 15, 25)
    shapes = [ShapeInput(None, "c004", MASK, mask=pixels)]
    kept = labels.import_shape_reference(
        pid, ids[1], shapes, True, "measure_some", annotation_type=SEGMENTATION
    )
    assert (kept.outcome, kept.boxes) == ("set", 1)
    again = labels.import_shape_reference(
        pid, ids[1], shapes, True, "measure_some", annotation_type=SEGMENTATION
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


def test_a_reference_of_shapes_on_a_labelled_image_counts_as_seen(labels, shapes_project):
    pid, ids = shapes_project
    triangle = [ShapeInput(None, "c002", POLYGON, points=TRIANGLE)]
    labels.set_shapes(pid, ids[0], triangle, 0, annotation_type=SEGMENTATION)
    labels.import_shape_reference(pid, ids[0], triangle, False, "measure_all", annotation_type=SEGMENTATION)
    stored = labels._read(pid, ids[0]).record(SEGMENTATION).reference
    assert stored is not None and stored.seen_at is not None and "source" not in stored.objects[0]
    imported = [ShapeInput(None, "c003", POLYGON, points=TRIANGLE)]
    labels.import_shapes(pid, ids[1], imported, False, False, annotation_type=SEGMENTATION)
    same = labels.import_shape_reference(
        pid, ids[1], imported, False, "measure_all", annotation_type=SEGMENTATION
    )
    assert same.outcome == "same"  # already an example from the import: not also a reference
    assert labels.reserve(pid, [ids[1]], annotation_type=SEGMENTATION).boxes == 1
    with pytest.raises(ClassNotFound):
        labels.import_shapes(
            pid, ids[2], [ShapeInput(None, "c001", MASK)], False, False, annotation_type=SEGMENTATION
        )
    with pytest.raises(ImageNotFound):
        labels.import_shape_reference(
            pid, image_id(9), [], False, "measure_all", annotation_type=SEGMENTATION
        )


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


def test_accepting_a_suggested_mask_adds_a_confirmed_object_with_its_origin(labels, shapes_project):
    pid, ids = shapes_project
    shown = suggest_for_review(labels, pid, ids[0])
    ops = [ReviewOp("s2", "accept")]
    saved = labels.review(pid, ids[0], shown.rev, ops, annotation_type=SEGMENTATION, run="j1")
    (made,) = saved.objects
    assert (made["kind"], made["class"], made["source"]) == ("mask", "c002", CONFIRMED)
    assert made["from"]["suggestion"] == "s2" and made["from"]["level"] == "likely"
    assert made["png"] == shown.suggestions[1]["png"]  # the file of the suggestion is the mask
    assert [item["id"] for item in saved.suggestions] == ["s1"]
    assert (saved.rev, saved.updated["via"]) == (1, "accept")
    assert labels.mask_file(pid, ids[0], made["id"], annotation_type=SEGMENTATION).is_file()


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
    assert made["png"] != shown.suggestions[0]["png"]
    assert (labels._mask_pixels(pid, ids[0], made, 40, 30) == edited).all()
    second = labels.review(
        pid, ids[0], first.rev, [ReviewOp("s2", "correct", "c004")], annotation_type=SEGMENTATION
    )
    assert [item["source"] for item in second.objects] == [CORRECTED, CORRECTED]
    with pytest.raises(NoSuggestion):
        labels.review(pid, ids[0], second.rev, [ReviewOp("s2", "reject")], annotation_type=SEGMENTATION)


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
    assert len(mask_files_of(labels, pid, ids[0])) == 3  # the original of s1 stays for Undo
    undone = labels.undo_review(pid, ids[0], edited.rev, annotation_type=SEGMENTATION)
    assert undone.objects == ()
    assert [item["png"] for item in undone.suggestions] == [item["png"] for item in shown.suggestions]
    assert len(mask_files_of(labels, pid, ids[0])) == 2
    pixels = labels._mask_pixels(pid, ids[0], undone.suggestions[0], 40, 30)
    assert (pixels == block_mask(15, 15, 25, 35)).all()


def test_a_region_is_accepted_as_one_mask_object_per_connected_part(labels, shapes_project):
    pid, ids = shapes_project
    shown = suggest_for_review(labels, pid, ids[0], kind="region")
    saved = labels.review(
        pid, ids[0], shown.rev, [ReviewOp("s1", "accept")], batch=True, annotation_type=SEGMENTATION
    )
    assert [(item["kind"], item["class"], item["source"], item["via"]) for item in saved.objects] == [
        ("mask", "c002", ACCEPTED_BATCH, "batch")
    ] * 2
    assert saved.suggestions == () and len({item["png"] for item in saved.objects}) == 2
    assert sum(item["area"] for item in saved.objects) == pytest.approx(shown.suggestions[0]["area"])
    covered = labels.regions(pid, ids[0], annotation_type=SEGMENTATION)
    assert covered == {"c002": pytest.approx(shown.suggestions[0]["area"])}
    undone = labels.undo_review(pid, ids[0], saved.rev, annotation_type=SEGMENTATION)
    assert undone.objects == () and undone.suggestions[0]["kind"] == "region"
    assert undone.suggestions[0]["png"] == shown.suggestions[0]["png"]


def test_a_region_with_one_part_keeps_the_file_of_the_suggestion(labels, shapes_project):
    pid, ids = shapes_project
    labels.suggest_masks_many(
        pid,
        [(ids[0], [mask_guess("c002", block_mask(3, 3, 9, 9))], 2, "j1")],
        kind="region",
        annotation_type=SEGMENTATION,
    )
    shown = labels.get(pid, ids[0], annotation_type=SEGMENTATION)
    saved = labels.review(pid, ids[0], shown.rev, [ReviewOp("s1", "accept")], annotation_type=SEGMENTATION)
    assert [item["png"] for item in saved.objects] == [shown.suggestions[0]["png"]]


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


def test_undo_needs_a_review_as_the_last_write(labels, shapes_project):
    pid, ids = shapes_project
    shown = suggest_for_review(labels, pid, ids[0])
    saved = labels.review(pid, ids[0], shown.rev, [ReviewOp("s2", "accept")], annotation_type=SEGMENTATION)
    kept = [ShapeInput(item["id"], item["class"], MASK) for item in saved.objects]
    drawn = labels.set_shapes(pid, ids[0], kept, saved.rev, annotation_type=SEGMENTATION, complete=True)
    with pytest.raises(NothingToUndo):
        labels.undo_review(pid, ids[0], drawn.rev, annotation_type=SEGMENTATION)
    with pytest.raises(LabelConflict):
        labels.undo_review(pid, ids[0], saved.rev, annotation_type=SEGMENTATION)
