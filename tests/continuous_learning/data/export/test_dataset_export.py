"""Tests of export.dataset_export."""

import csv
import errno
import json
import shutil
import threading
from collections import Counter
from pathlib import Path

import pytest
from tests.continuous_learning.data.export.conftest import (
    BOX_SIZE,
    NAMES,
    VIDEO,
    WAIT,
    build_yolo,
    export,
    files_of,
    import_boxes,
    import_dataset,
    new_project,
)

from continuous_learning.core.errors_projects import ProjectBusy
from continuous_learning.data.export import dataset_export as module
from continuous_learning.data.export import files as export_files
from continuous_learning.data.export.dataset_export import submit_export
from continuous_learning.data.export.plan import (
    ExportOptions,
)
from continuous_learning.data.formats import yolo as yolo_format
from continuous_learning.data.formats.cvat_video import scan_cvat_video
from continuous_learning.data.formats.mot import scan_mot
from continuous_learning.data.importing.classification.labeled_csv import scan_csv
from continuous_learning.data.importing.classification.labeled_folder import FILE, ROOT, scan_folder
from continuous_learning.data.importing.classification.labeled_import import submit_import_labeled
from continuous_learning.data.importing.classification.labeled_names import NEW, UNLABELED
from continuous_learning.data.importing.classification.labeled_plan import ClassChoice, build_preview
from continuous_learning.data.importing.detection.box_import import submit_import_boxes
from continuous_learning.data.importing.detection.box_plan import scan_boxes
from continuous_learning.data.importing.segmentation.shape_import import submit_import_shapes
from continuous_learning.data.importing.segmentation.shape_plan import scan_shapes
from continuous_learning.data.media.image_collect import check_folder, hash_file
from continuous_learning.data.media.tags import Tags
from continuous_learning.labeling.boxes.boxes import BoxInput, flags_of
from continuous_learning.labeling.classes.constants import HUMAN
from continuous_learning.labeling.classes.summaries import ClassImport
from continuous_learning.projects.image_records import Candidate


def test_the_export_copies_originals_and_writes_the_csv_and_the_manifest(stack, source, tmp_path):
    projects, images, *_ = stack
    out = tmp_path / "out"
    ended = export(stack, source, out, include_masks=True)
    assert ended.state == "done" and ended.result is not None
    assert ended.result["counts"] == {
        "images": 6,
        "labeled": 5,
        "unlabeled": 1,
        "masks": 5,
        "classes": 2,
        "failed": 0,
    }
    assert ended.result["folder"] == str(out.resolve()) and ended.result["cancelled"] is False
    assert (ended.done, ended.total) == (6, 6) and ended.params["images"] == 6
    assert sorted(path.name for path in (out / "images").iterdir()) == ["Sem defeito", "Trinca", "_unlabeled"]
    stored = {key: images.original_of(key)[1] for key in images.load(source)}
    for row in csv.DictReader((out / "labels.csv").open(encoding="utf-8-sig", newline="")):
        assert hash_file(out / row["file"]) == row["image_id"] and stored[row["image_id"]].is_file()
    raw = (out / "labels.csv").read_bytes()
    assert (
        raw.startswith(b"\xef\xbb\xbf")
        and raw.splitlines()[0][3:] == b"image_id,file,class_id,class_name,source"
    )
    rows = list(csv.DictReader((out / "labels.csv").open(encoding="utf-8-sig", newline="")))
    assert {(row["class_name"], row["source"]) for row in rows} == {
        ("Trinca", "human"),
        ("Sem defeito", "human"),
        ("", ""),
    }
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["format_version"] == 1 and manifest["project"]["name"] == "Tiles"
    assert [(c["name"], c["images"]) for c in manifest["classes"]] == [("Trinca", 3), ("Sem defeito", 2)]
    assert manifest["counts"] == {"images": 6, "labeled": 5, "unlabeled": 1, "masks": 5}
    assert manifest["classes"][0]["color"].startswith("#") and manifest["scope"] == "all"
    assert manifest["layout"] == "folders" and manifest["app_version"] and manifest["exported"]
    assert manifest["files"]["masks"] == "masks" and str(tmp_path) not in json.dumps(manifest)
    assert len(list((out / "masks").rglob("*.png"))) == 5


def test_the_class_kept_to_measure_has_its_own_id_and_name_columns_in_the_csv(stack, source, tmp_path):
    """An image with only a reference class, when asked for, has no class but the reference columns."""
    projects, images, labels, *_ = stack
    loose = next(record.id for record, entry in labels.list_images(source, "all", 0, 10)[1] if entry is None)
    trinca = next(item.id for item in projects.get(source).classes if item.name == "Trinca")
    labels.import_references(source, [ClassImport(loose, trinca)], "measure_some")
    out = tmp_path / "out"
    assert export(stack, source, out, include_reference=True).state == "done"
    raw = (out / "labels.csv").read_bytes().splitlines()[0][3:]
    assert raw == b"image_id,file,class_id,class_name,source,reference_class_id,reference_class_name"
    rows = {
        row["image_id"]: row
        for row in csv.DictReader((out / "labels.csv").open(encoding="utf-8-sig", newline=""))
    }
    assert rows[loose]["class_name"] == "" and rows[loose]["reference_class_name"] == "Trinca"
    assert rows[loose]["reference_class_id"] == trinca
    assert sum(1 for row in rows.values() if row["reference_class_name"]) == 1
    assert (out / rows[loose]["file"]).is_file()


def test_the_tags_of_an_image_are_one_column_of_the_csv_and_none_without_tags(stack, source, tmp_path):
    projects, images, labels, classes, scheduler = stack
    ids = sorted(images.load(source))
    tags = Tags(projects)
    plain = scheduler.wait(
        submit_export(scheduler, images, labels, source, tmp_path / "plain", ExportOptions(), None, tags).id,
        WAIT,
    )
    assert plain.state == "done"
    header = (tmp_path / "plain" / "labels.csv").read_text(encoding="utf-8-sig").splitlines()[0]
    assert "tags" not in header.split(",")
    tags.add(source, ids[:2], "Night")
    tags.add(source, ids[:1], "supplier B")
    job = submit_export(scheduler, images, labels, source, tmp_path / "out", ExportOptions(), None, tags)
    assert scheduler.wait(job.id, WAIT).state == "done"
    rows = list(csv.DictReader((tmp_path / "out" / "labels.csv").open(encoding="utf-8-sig", newline="")))
    by_id = {row["image_id"]: row["tags"] for row in rows}
    assert by_id[ids[0]] == "Night;supplier B" and by_id[ids[1]] == "Night"
    assert sum(1 for cell in by_id.values() if not cell) == len(ids) - 2


def test_a_csv_export_has_one_folder_of_images_and_no_masks_unless_asked(stack, source, tmp_path):
    out = tmp_path / "flat"
    ended = export(stack, source, out, layout="csv", scope="labeled")
    assert ended.result is not None and ended.result["counts"]["images"] == 5
    assert not (out / "masks").exists() and len(list((out / "images").iterdir())) == 5
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["files"]["masks"] is None and manifest["layout"] == "csv"


def test_an_existing_empty_folder_is_used_and_kept(stack, source, tmp_path):
    out = tmp_path / "empty"
    out.mkdir()
    assert export(stack, source, out).state == "done" and (out / "manifest.json").is_file()


def test_a_cancel_removes_everything_the_export_created(stack, source, tmp_path, monkeypatch):
    projects, images, labels, classes, scheduler = stack
    out = tmp_path / "cancelled"
    reached, gate = threading.Event(), threading.Event()
    real = export_files._copy_file
    calls = []

    def slow(created, src, target, upright=False):
        calls.append(target)
        if len(calls) == 3:
            reached.set()
            assert gate.wait(WAIT)
        real(created, src, target, upright)

    monkeypatch.setattr(export_files, "_copy_file", slow)
    monkeypatch.setattr(export_files, "COPY_ROUND", 1)  # one image a round: the cancel comes between
    job = submit_export(scheduler, images, labels, source, out, ExportOptions())
    assert reached.wait(WAIT)
    assert projects.busy_reason(source) == "export"
    with pytest.raises(ProjectBusy):
        images.remove(source, list(images.load(source))[:1])
    scheduler.cancel(job.id)
    gate.set()
    ended = scheduler.wait(job.id, WAIT)
    assert ended.state == "cancelled" and ended.result is not None and ended.result["cancelled"] is True
    assert ended.result["counts"]["images"] == 0 and not out.exists()
    assert projects.busy_reason(source) is None


def test_a_cancel_keeps_a_folder_that_existed_but_empties_it(stack, source, tmp_path, monkeypatch):
    projects, images, labels, classes, scheduler = stack
    out = tmp_path / "existing"
    out.mkdir()
    reached, gate = threading.Event(), threading.Event()
    real = export_files._copy_file
    calls = []

    def slow(created, src, target, upright=False):
        calls.append(target)
        if len(calls) == 2:
            reached.set()
            assert gate.wait(WAIT)
        real(created, src, target, upright)

    monkeypatch.setattr(export_files, "_copy_file", slow)
    monkeypatch.setattr(export_files, "COPY_ROUND", 1)  # one image a round: the cancel comes between
    job = submit_export(scheduler, images, labels, source, out, ExportOptions())
    assert reached.wait(WAIT)
    scheduler.cancel(job.id)
    gate.set()
    assert scheduler.wait(job.id, WAIT).state == "cancelled"
    assert out.is_dir() and list(out.iterdir()) == []


@pytest.mark.parametrize(
    "failure, expected",
    [
        (OSError(28, "full"), "disk_full"),
        (PermissionError(), "export_folder_not_writable"),
        (OSError(5, "io"), "export_write_failed"),
        (OSError(errno.ENAMETOOLONG, "long"), "export_path_too_long"),
    ],
)
def test_a_disk_failure_stops_the_export_and_removes_what_was_written(
    stack, source, tmp_path, monkeypatch, failure, expected
):
    out = tmp_path / "broken"
    real = shutil.copyfileobj
    calls = []

    def fail(reader, writer, size):
        calls.append(1)
        if len(calls) == 3:
            raise failure
        real(reader, writer, size)

    monkeypatch.setattr(shutil, "copyfileobj", fail)
    ended = export(stack, source, out)
    assert ended.state == "failed" and ended.error_code == expected
    assert not out.exists()


def test_an_image_whose_original_is_gone_is_reported_and_left_out(stack, source, tmp_path):
    projects, images, *_ = stack
    first = next(iter(images.load(source)))
    record_, path = images.original_of(first)
    path.unlink()
    out = tmp_path / "gone"
    ended = export(stack, source, out)
    assert ended.state == "done" and ended.result is not None
    assert ended.result["counts"]["images"] == 5 and ended.result["counts"]["failed"] == 1
    assert (
        ended.result["failed"][0]["name"] == record_.name
        and ended.result["failed"][0]["code"] == "damaged_file"
    )
    assert len(list(csv.DictReader((out / "labels.csv").open(encoding="utf-8-sig", newline="")))) == 5
    assert len(list((out / "images").rglob("*.jpg"))) == 5


def test_a_damaged_picture_is_reported_and_left_out(stack, source, tmp_path):
    projects, images, *_ = stack
    record_, path = images.original_of(next(iter(images.load(source))))
    path.write_bytes(b"not a picture any more")
    out = tmp_path / "damaged"
    ended = export(stack, source, out)
    assert ended.state == "done" and ended.result is not None
    assert [(item["name"], item["code"]) for item in ended.result["failed"]] == [
        (record_.name, "damaged_file")
    ]
    assert len(list((out / "images").rglob("*.jpg"))) == 5


def test_an_unexpected_failure_of_one_copy_removes_every_file_of_the_round(
    stack, source, tmp_path, monkeypatch
):
    real = export_files._copy_file
    calls = []

    def fail_once(created, source_path, target, upright=False):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("unexpected")
        real(created, source_path, target, upright)

    monkeypatch.setattr(export_files, "_copy_file", fail_once)
    out = tmp_path / "unexpected"
    ended = export(stack, source, out)
    assert ended.state == "failed" and len(calls) > 2  # the other copies of the round went on
    assert not out.exists()


def test_a_missing_mask_leaves_its_image_out_whole(stack, source, tmp_path):
    projects, images, *_ = stack
    with_mask = next(item for item in images.load(source).values() if item.masks)
    images.mask_path(with_mask.masks[0].id, with_mask.masks[0].ext).unlink()
    out = tmp_path / "nomask"
    ended = export(stack, source, out, include_masks=True)
    # the five masks are the same file in the store, so all five images that have one are left out
    assert ended.result is not None and ended.result["counts"]["failed"] == 5
    assert ended.result["counts"]["images"] == 1 and len(list((out / "images").rglob("*.jpg"))) == 1
    assert not (out / "masks").exists()


def test_the_failed_list_is_limited_but_counted(stack, source, tmp_path, monkeypatch):
    monkeypatch.setattr(module, "FAILED_KEPT", 1)
    projects, images, *_ = stack
    for key in list(images.load(source))[:3]:
        images.original_of(key)[1].unlink()
    ended = export(stack, source, tmp_path / "many")
    assert ended.result is not None and len(ended.result["failed"]) == 1
    assert ended.result["failed_omitted"] == 2 and ended.result["counts"]["failed"] == 3


def test_a_missing_folder_that_cannot_be_created_is_a_permission_failure(
    stack, source, tmp_path, monkeypatch
):
    real = Path.mkdir

    def refuse(self, *args, **kwargs):
        if self.name == "nope":
            raise PermissionError
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", refuse)
    ended = export(stack, source, tmp_path / "nope")
    assert ended.state == "failed" and ended.error_code == "export_folder_not_writable"


def test_folders_round_trip_keeps_images_names_and_labels(stack, source, tmp_path):
    projects, images, labels, *_ = stack
    out = tmp_path / "round"
    assert export(stack, source, out, scope="labeled", include_masks=True).state == "done"
    again = import_dataset(stack, "Again", out, FILE, 1, {"Trinca": "Trinca", "Sem defeito": "Sem defeito"})
    names = {item.id: item.name for item in projects.get(source).classes}
    renamed = {item.id: item.name for item in projects.get(again).classes}

    def snapshot(pid, class_names):
        found = {}
        for image_id in images.load(pid):
            label = labels.get(pid, image_id).class_label
            found[image_id] = None if label is None else class_names[label.class_id]
        return found

    wanted = {key: value for key, value in snapshot(source, names).items() if value is not None}
    assert snapshot(again, renamed) == wanted
    assert len(wanted) == 5
    masks = sum(len(record_.masks) for record_ in images.load(again).values())
    assert masks == 5  # the masks/ tree is paired again with its images


def test_csv_round_trip_keeps_images_names_and_labels(stack, source, tmp_path):
    projects, images, labels, classes, scheduler = stack
    out = tmp_path / "csvround"
    assert export(stack, source, out, layout="csv").state == "done"
    found = scan_csv(out / "labels.csv", None, None)
    assert (found.file_column, found.class_column) == ("file", "class_name")
    pid = projects.create("FromCsv").id
    choices = [ClassChoice("Trinca", NEW), ClassChoice("Sem defeito", NEW)]
    job = submit_import_labeled(
        scheduler,
        images,
        labels,
        classes,
        pid,
        found.scan,
        choices,
        False,
        False,
        {},
        import_unclassified=True,
    )
    assert scheduler.wait(job.id, WAIT).state == "done"
    names = {item.id: item.name for item in projects.get(pid).classes}
    old = {item.id: item.name for item in projects.get(source).classes}
    expected = {}
    for image_id in images.load(source):
        label = labels.get(source, image_id).class_label
        expected[image_id] = None if label is None else old[label.class_id]
    got = {}
    for image_id in images.load(pid):
        label = labels.get(pid, image_id).class_label
        got[image_id] = None if label is None else names[label.class_id]
    assert {key: value for key, value in expected.items() if value} == {k: v for k, v in got.items() if v}
    assert set(got) == set(expected)
    assert {item.name for item in projects.get(pid).classes} == {"Trinca", "Sem defeito"}


def test_the_unlabeled_folder_of_an_export_is_imported_without_a_label(stack, source, tmp_path):
    projects, images, labels, classes, scheduler = stack
    out = tmp_path / "all"
    assert export(stack, source, out).state == "done"
    found = scan_folder(check_folder(str(out / "images")), ROOT, 1)
    pid = projects.create("Back").id
    choices = [
        ClassChoice("Trinca", NEW),
        ClassChoice("Sem defeito", NEW),
        ClassChoice("_unlabeled", UNLABELED),
    ]
    job = submit_import_labeled(
        scheduler, images, labels, classes, pid, found.scan, choices, False, False, {}
    )
    ended = scheduler.wait(job.id, WAIT)
    assert ended.result is not None and ended.result["labels"]["unlabeled"] == 1
    assert ended.result["labels"]["set"] == 5 and set(images.load(pid)) == set(images.load(source))
    assert labels.summary(pid).labeled == 5 and labels.summary(pid).unlabeled == 1


def test_a_file_another_program_has_open_is_still_a_write_failure(stack, source, tmp_path, monkeypatch):
    def busy(reader, writer, size):
        error = PermissionError(13, "in use")
        error.winerror = 32
        raise error

    monkeypatch.setattr(shutil, "copyfileobj", busy)
    ended = export(stack, source, tmp_path / "busy")
    assert ended.state == "failed" and ended.error_code == "export_write_failed"


def test_an_exported_folder_is_recognised_and_the_class_folders_are_suggested(stack, source, tmp_path):
    projects, images, labels, *_ = stack
    out = tmp_path / "exported"
    assert export(stack, source, out, scope="labeled", include_masks=True).state == "done"
    found = scan_folder(check_folder(str(out)))
    assert found.export is not None and found.export.is_root and found.export.layout == "folders"
    assert found.export.csv == out.resolve() / "labels.csv"
    assert (found.anchor, found.level) == (ROOT, 2)
    assert found.suggested.names == 2 and sorted(set(found.scan.keys), key=str) == ["Sem defeito", "Trinca"]
    preview = build_preview(found.scan, projects.get(source).classes, True)
    assert [(g.name, g.images, g.masks) for g in preview.groups] == [("Sem defeito", 2, 2), ("Trinca", 3, 3)]
    assert preview.total_images == 5 and preview.total_masks == 5 and preview.masks_unsure == 0
    assert [g.suggestion.action for g in preview.groups] == ["existing", "existing"]


def test_the_preview_of_an_exported_folder_matches_the_result_of_importing_it(stack, source, tmp_path):
    projects, images, labels, classes, scheduler = stack
    out = tmp_path / "exported"
    assert export(stack, source, out, scope="labeled", include_masks=True).state == "done"
    found = scan_folder(check_folder(str(out)))
    preview = build_preview(found.scan, [], True)
    pid = projects.create("Back").id
    choices = [ClassChoice(g.name, NEW) for g in preview.groups]
    job = submit_import_labeled(scheduler, images, labels, classes, pid, found.scan, choices, False, True, {})
    ended = scheduler.wait(job.id, WAIT)
    assert ended.result is not None
    counts = ended.result["counts"]
    assert (counts["added"], counts["masks"], counts["masks_unsure"]) == (5, 5, 0)
    assert counts["added"] == preview.total_images and counts["masks"] == preview.total_masks
    assert sorted(item.name for item in projects.get(pid).classes) == ["Sem defeito", "Trinca"]


def test_the_images_folder_of_an_export_is_recognised_but_not_as_the_root(stack, source, tmp_path):
    out = tmp_path / "exported"
    assert export(stack, source, out, scope="labeled", include_masks=True).state == "done"
    found = scan_folder(check_folder(str(out / "images")))
    assert found.export is not None and not found.export.is_root and found.export.root == out.resolve()
    assert (found.anchor, found.level) == (ROOT, 1)  # the class folders are right under it
    assert sorted(set(found.scan.keys), key=str) == ["Sem defeito", "Trinca"]


def test_a_flat_export_has_no_class_folders_and_points_to_its_csv(stack, source, tmp_path):
    out = tmp_path / "flat"
    assert export(stack, source, out, layout="csv").state == "done"
    found = scan_folder(check_folder(str(out)))
    assert found.export is not None and found.export.layout == "csv"
    assert found.suggested.names == 0 and set(found.scan.keys) == {None}
    assert (found.anchor, found.level) == (ROOT, 2)


def test_other_folders_are_not_taken_for_an_export(tmp_path, dataset):
    root = dataset.build(tmp_path / "plain", {"a": 2, "b": 2})
    assert scan_folder(check_folder(str(root))).export is None
    fake = dataset.build(tmp_path / "fake", {"images": 1})
    (fake / "manifest.json").write_text("not json", encoding="utf-8")
    (fake / "labels.csv").write_text("x", encoding="utf-8")
    assert scan_folder(check_folder(str(fake))).export is None
    (fake / "manifest.json").write_text("[]", encoding="utf-8")
    assert scan_folder(check_folder(str(fake))).export is None


def test_the_manifest_records_the_tasks_and_their_job_size(stack, tmp_path, two_tasks):
    projects, images, labels, classes, scheduler = stack
    pid, tasks, first, second = two_tasks
    out = tmp_path / "out_all"
    job = submit_export(scheduler, images, labels, pid, out, ExportOptions(), tasks)
    assert scheduler.wait(job.id, WAIT).state == "done"
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["tasks"] == [
        {"id": first.id, "name": "Task 1", "job_size": 2, "images": 3},
        {"id": second.id, "name": "Field", "job_size": None, "images": 2},
    ]
    one = tmp_path / "out_one"
    job = submit_export(scheduler, images, labels, pid, one, ExportOptions(task=second.id), tasks)
    ended = scheduler.wait(job.id, WAIT)
    assert ended.state == "done" and ended.params["task"] == second.id and ended.params["images"] == 2
    manifest = json.loads((one / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["tasks"] == [{"id": second.id, "name": "Field", "job_size": None, "images": 2}]
    assert manifest["counts"]["images"] == 2 and manifest["counts"]["labeled"] == 1


def test_an_export_without_the_task_store_has_no_tasks_in_the_manifest(stack, tmp_path, source):
    out = tmp_path / "plain"
    ended = export(stack, source, out)
    assert ended.state == "done"
    assert json.loads((out / "manifest.json").read_text(encoding="utf-8"))["tasks"] == []


# ---------- boxes: COCO, YOLO and CVAT XML ----------


def boxes_of(stack, pid):
    """``{file name: sorted [(class name, bbox)]}`` of the labelled images, and the names marked complete."""
    projects, images, labels, _, _ = stack
    names = {item.id: item.name for item in projects.get(pid).classes_of("detection")}
    found, complete = {}, set()
    for image_id, record in images.load(pid).items():
        label = labels.get(pid, image_id, annotation_type="detection")
        if label.state == "unlabeled":
            continue
        found[record.name] = sorted((names[item["class"]], tuple(item["bbox"])) for item in label.objects)
        if label.complete:
            complete.add(record.name)
    return found, complete


@pytest.fixture
def boxes_source(stack, tmp_path, make_image):
    """A detection project made from a YOLO folder with three classes; the second image is complete."""
    expected = build_yolo(tmp_path / "yolo", make_image)
    pid = new_project(stack, "Boxes")
    import_boxes(stack, pid, tmp_path / "yolo", "yolo")
    return pid, expected


@pytest.mark.parametrize("annotation_format", ["coco", "yolo", "cvat", "voc", "labelme"])
def test_exporting_boxes_and_importing_them_again_gives_the_same_boxes(
    stack, tmp_path, boxes_source, annotation_format
):
    pid, expected = boxes_source
    done = export(stack, pid, tmp_path / "out", annotation_type="detection", format=annotation_format)
    assert done.state == "done"
    assert done.result["counts"]["images"] == 6 and done.result["counts"]["boxes"] == sum(
        map(len, expected.values())
    )
    assert done.result["layout"] == annotation_format
    again = new_project(stack, "Again")
    import_boxes(stack, again, tmp_path / "out", annotation_format)
    before, before_complete = boxes_of(stack, pid)
    after, after_complete = boxes_of(stack, again)
    assert before == expected | {"img1.jpg": []}  # the empty file is an image with no box
    assert before_complete == set(before)  # the files list every object: every image is complete
    assert (after, after_complete) == (before, before_complete)  # in every format, No object included
    stored = json.loads((tmp_path / "out" / "manifest.json").read_text(encoding="utf-8"))
    assert stored["format"] == annotation_format and stored["type"] == "detection"
    assert stored["counts"]["boxes"] == sum(map(len, expected.values()))
    assert [item["name"] for item in stored["classes"]] == [item.name for item in stack[0].get(pid).classes]
    assert sum(item["boxes"] for item in stored["classes"]) == stored["counts"]["boxes"]


@pytest.mark.parametrize("annotation_format", ["coco", "yolo", "cvat", "voc", "labelme"])
def test_an_unlabeled_image_stays_unlabeled_after_an_export_and_an_import(
    stack, tmp_path, boxes_source, make_image, annotation_format
):
    pid, _ = boxes_source
    extra = make_image(tmp_path / "extra" / "extra.jpg", seed=500, size=BOX_SIZE)
    stack[1].ingest(pid, [Candidate(extra, "extra.jpg", str(extra.parent))])
    export(stack, pid, tmp_path / "out", annotation_type="detection", format=annotation_format)
    stored = json.loads((tmp_path / "out" / "manifest.json").read_text(encoding="utf-8"))
    assert stored["unlabeled_images"] == ["images/extra.jpg"] and stored["in_progress_images"] == []
    again = new_project(stack, "Again")
    import_boxes(stack, again, tmp_path / "out", annotation_format)
    assert sorted(item.name for item in stack[1].load(again).values()) == sorted(
        item.name for item in stack[1].load(pid).values()
    )
    assert boxes_of(stack, again) == boxes_of(stack, pid)  # extra.jpg has no label, img1.jpg No object


def roles_of(stack, pid):
    """``{file name: "teach" or "measure"}`` of the images with boxes, drawn or kept to measure."""
    found = {}
    for image_id, record in stack[1].load(pid).items():
        label = stack[2].get(pid, image_id, annotation_type="detection")
        if label.objects:
            found[record.name] = "teach"
        elif label.reference is not None and label.reference.objects:
            found[record.name] = "measure"
    return found


@pytest.mark.parametrize("annotation_format", ["coco", "yolo", "cvat", "voc", "labelme"])
def test_the_images_that_teach_and_the_ones_kept_to_measure_survive_an_export_and_an_import(
    stack, tmp_path, make_image, annotation_format
):
    root = tmp_path / "src"
    build_yolo(root, make_image, 8)
    pid = new_project(stack, "Roles")
    projects, images, labels, classes, scheduler = stack
    scan = scan_boxes(root, "yolo")
    choices = [ClassChoice(name, NEW) for name in NAMES]
    job = submit_import_boxes(
        scheduler, images, labels, classes, pid, scan, choices, False, {}, purpose="measure_all"
    )
    assert scheduler.wait(job.id, WAIT).state == "done"
    by_name = {item.name: item.id for item in projects.get(pid).classes_of("detection")}
    names = {key: record.name for key, record in images.load(pid).items()}
    for image_id in [key for key, name in names.items() if name in ("img0.jpg", "img2.jpg", "img3.jpg")]:
        boxes = [BoxInput(None, by_name[NAMES[0]], [0.1, 0.1, 0.5, 0.5], HUMAN)]
        labels.set_boxes(pid, image_id, boxes, 0, complete=True)
    before = roles_of(stack, pid)
    assert sorted(before.values()).count("teach") == 3 and sorted(before.values()).count("measure") == 4
    out = tmp_path / "out"
    export(stack, pid, out, annotation_type="detection", format=annotation_format, include_reference=True)
    stored = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert len(stored["kept_to_measure_images"]) == 5  # img1 has no box
    again = new_project(stack, "Again")
    files = {"coco": "annotations.json", "cvat": "annotations.xml"}
    scan = scan_boxes(
        out / files[annotation_format] if annotation_format in files else out, annotation_format
    )
    scan_choices = [ClassChoice(name, NEW) for name in {b.name for i in scan.images for b in i.boxes}]
    job = submit_import_boxes(
        scheduler, images, labels, classes, again, scan, scan_choices, False, {}, purpose="teach_some"
    )
    assert scheduler.wait(job.id, WAIT).state == "done"
    assert roles_of(stack, again) == before


class ReadsByThread:
    """Wrap ``Labels.get``: count the reads of the main thread (a request) and of the others (a job)."""

    def __init__(self, read):
        self.read, self.in_main, self.elsewhere = read, 0, 0

    def __call__(self, *args, **kwargs):
        if threading.current_thread() is threading.main_thread():
            self.in_main += 1
        else:
            self.elsewhere += 1
        return self.read(*args, **kwargs)


def test_the_request_queues_the_export_of_boxes_without_reading_them(
    stack, tmp_path, boxes_source, monkeypatch
):
    pid, expected = boxes_source
    _, images, labels, _, scheduler = stack
    counted = ReadsByThread(labels.get)
    monkeypatch.setattr(labels, "get", counted)
    options = ExportOptions(annotation_type="detection", format="coco")
    job = submit_export(scheduler, images, labels, pid, tmp_path / "out", options)
    assert job.params["images"] == 6
    done = scheduler.wait(job.id, WAIT)
    assert done.state == "done" and done.result["counts"]["boxes"] == sum(map(len, expected.values()))
    assert (
        counted.in_main == 0 and counted.elsewhere > 0
    )  # every label was read by the job, none by the request


def flagged_boxes(stack, pid):
    """``{file name: sorted [(class name, bbox, flags)]}`` of the labelled images."""
    projects, images, labels, _, _ = stack
    names = {item.id: item.name for item in projects.get(pid).classes_of("detection")}
    found = {}
    for image_id, record in images.load(pid).items():
        label = labels.get(pid, image_id, annotation_type="detection")
        found[record.name] = sorted(
            (names[item["class"]], tuple(item["bbox"]), tuple(sorted(flags_of(item))))
            for item in label.objects
        )
    return found


@pytest.mark.parametrize("annotation_format", ["coco", "cvat", "voc", "labelme"])
def test_the_flags_of_the_boxes_come_back_after_an_export_and_an_import(
    stack, tmp_path, boxes_source, annotation_format
):
    pid, _ = boxes_source
    _, images, labels, _, _ = stack
    marks = [{"occluded"}, {"truncated", "difficult"}, set()]
    for image_id in images.load(pid):
        label = labels.get(pid, image_id, annotation_type="detection")
        if not label.objects:
            continue
        boxes = [
            BoxInput(item["id"], item["class"], item["bbox"], flags=frozenset(marks[number % 3]))
            for number, item in enumerate(label.objects)
        ]
        labels.set_boxes(
            pid, image_id, boxes, label.rev, complete=label.complete, annotation_type="detection"
        )
    export(stack, pid, tmp_path / "out", annotation_type="detection", format=annotation_format)
    again = new_project(stack, "Again")
    import_boxes(stack, again, tmp_path / "out", annotation_format)
    before = flagged_boxes(stack, pid)
    assert any(flags for boxes in before.values() for _, _, flags in boxes)
    assert flagged_boxes(stack, again) == before


def test_the_files_of_each_format_are_where_the_import_looks_for_them(stack, tmp_path, boxes_source):
    pid, _ = boxes_source
    listed = {}
    for annotation_format in ("coco", "yolo", "cvat", "voc", "labelme"):
        folder = tmp_path / f"out_{annotation_format}"
        export(stack, pid, folder, annotation_type="detection", format=annotation_format)
        listed[annotation_format] = sorted(
            item.relative_to(folder).as_posix() for item in folder.rglob("*") if item.is_file()
        )
    images = [f"images/img{number}.jpg" for number in range(6)]
    assert listed["coco"] == ["annotations.json", *images, "manifest.json"]
    assert listed["cvat"] == ["annotations.xml", *images, "manifest.json"]
    assert listed["labelme"] == [
        *(f"annotations/img{number}.json" for number in range(6)),
        *images,
        "manifest.json",
    ]
    assert listed["voc"] == [
        *(f"annotations/img{number}.xml" for number in range(6)),
        *images,
        "manifest.json",
    ]
    assert listed["yolo"] == [
        "classes.txt",
        "data.yaml",
        *images,
        *(f"labels/img{number}.txt" for number in range(6)),
        "manifest.json",
    ]
    assert (tmp_path / "out_yolo" / "labels" / "img1.txt").read_text(encoding="utf-8") == ""  # complete
    names = "".join(f"{name}\n" for name in NAMES)  # the order of the names file of the source
    assert (tmp_path / "out_yolo" / "classes.txt").read_text(encoding="utf-8") == names


def test_an_unlabeled_image_is_exported_but_has_no_label(stack, tmp_path, boxes_source, make_image):
    pid, _ = boxes_source
    extra = make_image(tmp_path / "extra" / "extra.jpg", seed=500, size=BOX_SIZE)
    stack[1].ingest(pid, [Candidate(extra, "extra.jpg", str(extra.parent))])
    export(stack, pid, tmp_path / "all", annotation_type="detection", format="yolo")
    assert (tmp_path / "all" / "images" / "extra.jpg").is_file() and not (
        tmp_path / "all" / "labels" / "extra.txt"
    ).exists()
    export(stack, pid, tmp_path / "all_voc", annotation_type="detection", format="voc")
    assert (tmp_path / "all_voc" / "images" / "extra.jpg").is_file() and not (
        tmp_path / "all_voc" / "annotations" / "extra.xml"
    ).exists()
    done = export(
        stack, pid, tmp_path / "labeled", annotation_type="detection", format="coco", scope="labeled"
    )
    assert done.result["counts"]["images"] == 6 and done.result["counts"]["unlabeled"] == 0
    data = json.loads((tmp_path / "labeled" / "annotations.json").read_text(encoding="utf-8"))
    assert "extra.jpg" not in [item["file_name"] for item in data["images"]]
    whole = export(stack, pid, tmp_path / "whole", annotation_type="detection", format="coco")
    assert whole.result["counts"]["images"] == 7 and whole.result["counts"]["unlabeled"] == 1


def test_images_that_share_a_stem_get_two_label_files(stack, tmp_path, make_image):
    root = tmp_path / "src"
    make_image(root / "a.jpg", seed=1, size=BOX_SIZE)
    make_image(root / "a.png", seed=2, size=BOX_SIZE)
    (root / "a.txt").write_text("0 0.5 0.5 0.4 0.4\n", encoding="utf-8")  # one label file for both names
    scan = scan_boxes(root, "yolo")
    assert [item.candidate.name for item in scan.images] == ["a.jpg", "a.png"]
    pid = new_project(stack, "Stems")
    import_boxes(stack, pid, root, "yolo")
    export(stack, pid, tmp_path / "out", annotation_type="detection", format="yolo")
    labels = sorted(item.name for item in (tmp_path / "out" / "labels").iterdir())
    pictures = sorted(item.name for item in (tmp_path / "out" / "images").iterdir())
    assert labels == ["a.txt", "a_2.txt"] and pictures == ["a.jpg", "a_2.png"]


def test_the_boxes_kept_to_measure_are_exported_when_asked(stack, tmp_path, make_image):
    root = tmp_path / "src"
    expected = build_yolo(root, make_image, 4)
    pid = new_project(stack, "Reference asked")
    projects, images, labels, classes, scheduler = stack
    scan = scan_boxes(root, "yolo")
    choices = [ClassChoice(name, NEW) for name in NAMES]
    job = submit_import_boxes(
        scheduler, images, labels, classes, pid, scan, choices, False, {}, purpose="measure_all"
    )
    assert scheduler.wait(job.id, WAIT).state == "done"
    total = sum(len(boxes) for boxes in expected.values())
    done = export(
        stack, pid, tmp_path / "coco", annotation_type="detection", format="coco", include_reference=True
    )
    assert done.result["counts"]["boxes"] == total
    assert done.result["counts"]["labeled"] == len(expected)
    data = json.loads((tmp_path / "coco" / "annotations.json").read_text(encoding="utf-8"))
    assert len(data["annotations"]) == total
    assert sorted(item["file_name"] for item in data["images"]) == sorted(expected)
    as_yolo = export(
        stack, pid, tmp_path / "yolo", annotation_type="detection", format="yolo", include_reference=True
    )
    assert as_yolo.result["counts"]["boxes"] == total
    labels_on_disk = sorted(item.name for item in (tmp_path / "yolo" / "labels").iterdir())
    assert labels_on_disk == ["img0.txt", "img1.txt", "img2.txt", "img3.txt"]
    assert (tmp_path / "yolo" / "labels" / "img0.txt").read_text(encoding="utf-8") != ""


def test_a_label_with_boxes_of_its_own_exports_only_those_when_reference_is_asked(
    stack, tmp_path, make_image
):
    """The reference is for the images that have no box of their own; the manifest counts follow."""
    root = tmp_path / "src"
    expected = build_yolo(root, make_image, 4)
    pid = new_project(stack, "Own and reference")
    projects, images, labels, classes, scheduler = stack
    scan = scan_boxes(root, "yolo")
    choices = [ClassChoice(name, NEW) for name in NAMES]
    job = submit_import_boxes(
        scheduler, images, labels, classes, pid, scan, choices, False, {}, purpose="measure_all"
    )
    assert scheduler.wait(job.id, WAIT).state == "done"
    by_name = {item.name: item.id for item in projects.get(pid).classes_of("detection")}
    image_id = next(key for key, record in images.load(pid).items() if record.name == "img0.jpg")
    labels.set_boxes(pid, image_id, [BoxInput(None, by_name[NAMES[2]], [0.1, 0.1, 0.5, 0.5], HUMAN)], 0)
    wanted = Counter(name for file, boxes in expected.items() if file != "img0.jpg" for name, _ in boxes)
    wanted[NAMES[2]] += 1
    done = export(
        stack, pid, tmp_path / "yolo", annotation_type="detection", format="yolo", include_reference=True
    )
    assert done.result["counts"]["boxes"] == sum(wanted.values())
    own = (tmp_path / "yolo" / "labels" / "img0.txt").read_text(encoding="utf-8").splitlines()
    assert len(own) == 1 and own[0].split()[0] == str(NAMES.index(NAMES[2]))
    manifest = json.loads((tmp_path / "yolo" / "manifest.json").read_text(encoding="utf-8"))
    assert {item["name"]: item["boxes"] for item in manifest["classes"]} == {
        name: wanted.get(name, 0) for name in NAMES
    }
    assert manifest["counts"]["boxes"] == sum(wanted.values())


def test_a_failure_while_writing_the_annotations_removes_what_was_written(
    stack, tmp_path, boxes_source, monkeypatch
):
    pid, _ = boxes_source
    _, images, labels, _, scheduler = stack
    monkeypatch.setattr(yolo_format, "yolo_yaml", lambda classes: 1 / 0)
    done = export(stack, pid, tmp_path / "out", annotation_type="detection", format="yolo")
    assert done.state == "failed" and not (tmp_path / "out").exists()


def test_an_image_with_several_classes_lists_them_all_in_the_csv(stack, tmp_path, dataset):
    """A project with several classes per image joins the classes of an image (and its reference) by ``;``.

    An image labelled (or kept to measure) with none of the classes writes ``_none``, which the import reads.
    """
    projects, images, labels, classes, scheduler = stack
    pid = projects.create("Scenes", multi_label=True).id
    for name in ("Sky", "Tree", "Car"):
        classes.add(pid, name)
    root = tmp_path / "scenes"
    dataset.build(root, {"loose": 4})
    images.ingest(pid, scan_folder(check_folder(str(root)), ROOT, 1).scan.candidates)
    first, second, third, fourth = sorted(record.id for record, _ in labels.list_images(pid, "all", 0, 10)[1])
    labels.set_classes(pid, first, ["c001", "c002", "c003"], 0)
    labels.set_classes(pid, second, ["c002", "c003"], 0)
    labels.reserve(pid, [second])
    labels.set_classes(pid, third, [], 0)
    labels.set_classes(pid, fourth, [], 0)
    labels.reserve(pid, [fourth])
    out = tmp_path / "out"
    assert export(stack, pid, out, include_reference=True).state == "done"
    rows = {
        row["image_id"]: row
        for row in csv.DictReader((out / "labels.csv").open(encoding="utf-8-sig", newline=""))
    }
    assert (rows[first]["class_id"], rows[first]["class_name"]) == ("c001;c002;c003", "Sky;Tree;Car")
    reference = ("reference_class_id", "reference_class_name")
    assert [rows[second][key] for key in ("class_name", *reference)] == ["", "c002;c003", "Tree;Car"]
    assert [rows[third][key] for key in ("class_id", "class_name", *reference)] == ["_none", "_none", "", ""]
    assert [rows[fourth][key] for key in ("class_name", *reference)] == ["", "_none", "_none"]


def numbered_folder(root, make_image, lines):
    """A YOLO folder with no names file whose two images carry ``lines`` (class numbers with gaps)."""
    (root / "labels").mkdir(parents=True)
    for number in range(2):
        make_image(root / "images" / f"img{number}.jpg", seed=number + 1, size=BOX_SIZE)
        (root / "labels" / f"img{number}.txt").write_text(
            "".join(f"{line}\n" for line in lines), encoding="utf-8"
        )


def test_a_yolo_round_trip_keeps_the_class_numbers_and_fills_the_gaps(stack, tmp_path, make_image):
    root = tmp_path / "src"
    lines = ["45 0.500000 0.500000 0.400000 0.400000", "3 0.250000 0.250000 0.200000 0.200000"]
    numbered_folder(root, make_image, lines)
    pid = new_project(stack, "Numbers")
    import_boxes(stack, pid, root, "yolo")
    done = export(stack, pid, tmp_path / "out", annotation_type="detection", format="yolo")
    written = (tmp_path / "out" / "labels" / "img0.txt").read_text(encoding="utf-8").splitlines()
    assert sorted(line.split()[0] for line in written) == ["3", "45"]
    names = (tmp_path / "out" / "classes.txt").read_text(encoding="utf-8").splitlines()
    assert len(names) == 46 and names[45] == "45" and names[3] == "3" and names[4] == "4"
    assert '  45: "45"\n' in (tmp_path / "out" / "data.yaml").read_text(encoding="utf-8")
    assert "renumbered" not in done.result["counts"]


def test_a_yolo_import_with_names_keeps_its_numbers_and_names_the_gaps(stack, tmp_path, make_image):
    root = tmp_path / "src"
    (root / "labels").mkdir(parents=True)
    make_image(root / "images" / "a.jpg", seed=1, size=BOX_SIZE)
    (root / "labels" / "a.txt").write_text("3 0.5 0.5 0.4 0.4\n1 0.2 0.2 0.1 0.1\n", encoding="utf-8")
    source = ["Crack", "Free", "Blow", "Dent", "Scratch"]
    (root / "data.yaml").write_text(
        "names:\n" + "".join(f"  {n}: {name}\n" for n, name in enumerate(source)), encoding="utf-8"
    )
    pid = new_project(stack, "Names")
    import_boxes(stack, pid, root, "yolo")
    done = export(stack, pid, tmp_path / "out", annotation_type="detection", format="yolo")
    written = (tmp_path / "out" / "labels" / "a.txt").read_text(encoding="utf-8").splitlines()
    assert [line.split()[0] for line in written] == ["3", "1"]
    assert (tmp_path / "out" / "classes.txt").read_text(encoding="utf-8").splitlines() == source
    assert '  4: "Scratch"\n' in (tmp_path / "out" / "data.yaml").read_text(encoding="utf-8")
    assert "renumbered" not in done.result["counts"]


def test_classes_with_no_yolo_source_are_numbered_by_position_and_the_summary_says_so(
    stack, tmp_path, make_image
):
    root = tmp_path / "src"
    make_image(root / "a.jpg", seed=1, size=BOX_SIZE)
    coco = {
        "images": [{"id": 1, "file_name": "a.jpg", "width": BOX_SIZE[0], "height": BOX_SIZE[1]}],
        "annotations": [{"id": 1, "image_id": 1, "category_id": 7, "bbox": [2, 2, 10, 10]}],
        "categories": [{"id": 7, "name": "Crack"}],
    }
    (root / "annotations.json").write_text(json.dumps(coco), encoding="utf-8")
    pid = new_project(stack, "Names")
    import_boxes(stack, pid, root, "coco")
    done = export(stack, pid, tmp_path / "out", annotation_type="detection", format="yolo")
    assert done.result["counts"]["renumbered"] == 1


def test_a_yolo_seg_round_trip_keeps_the_class_numbers(stack, tmp_path, make_image):
    projects, images, labels, classes, scheduler = stack
    root = tmp_path / "seg"
    (root / "labels").mkdir(parents=True)
    make_image(root / "images" / "a.jpg", seed=1, size=BOX_SIZE)
    ring = "0.1 0.1 0.5 0.1 0.5 0.5 0.1 0.5"
    (root / "labels" / "a.txt").write_text(
        f"45 {ring}\n7 0.6 0.6 0.9 0.6 0.9 0.9 0.6 0.9\n", encoding="utf-8"
    )
    pid = projects.create("Seg numbers", types=["segmentation"]).id
    choices = [ClassChoice(name, NEW) for name in ("45", "7")]
    job = submit_import_shapes(
        scheduler,
        images,
        labels,
        classes,
        pid,
        scan_shapes(root, "yolo"),
        choices,
        False,
        {},
        "segmentation",
        purpose="teach_all",
    )
    assert scheduler.wait(job.id, WAIT).state == "done"
    export(stack, pid, tmp_path / "out", annotation_type="segmentation", format="yolo")
    written = (tmp_path / "out" / "labels" / "a.txt").read_text(encoding="utf-8").splitlines()
    assert sorted(line.split()[0] for line in written) == ["45", "7"]
    assert len((tmp_path / "out" / "classes.txt").read_text(encoding="utf-8").splitlines()) == 46


def pixels(left, top, width, height):
    return (left * BOX_SIZE[0], top * BOX_SIZE[1], width * BOX_SIZE[0], height * BOX_SIZE[1])


def same_box(found, wanted):
    return all(abs(a - b) < 1e-4 for a, b in zip(found, wanted, strict=True))


def test_a_video_exported_as_mot_reads_back_with_its_tracks_and_held_boxes(stack, tmp_path, video_project):
    pid, _frames = video_project
    out = tmp_path / "mot"
    done = export(stack, pid, out, annotation_type="detection", format="mot", video=VIDEO)
    assert done.state == "done" and done.result["counts"]["images"] == 4
    assert sorted(files_of(out)) == [
        "gt/gt.txt",
        "gt/labels.txt",
        "img1/000001.jpg",
        "img1/000002.jpg",
        "img1/000003.jpg",
        "img1/000004.jpg",
        "manifest.json",
        "seqinfo.ini",
    ]
    scan = scan_mot(out)
    assert (scan.video, scan.frames, scan.size, scan.names) == ("clip.mp4", 4, BOX_SIZE, ["car", "bus"])
    found = {
        position: [(box.name, box.track, box.held) for box in boxes] for position, boxes in scan.boxes.items()
    }
    assert found == {
        0: [("car", 1, False)],
        1: [("car", 1, True)],
        2: [("car", 1, False), ("bus", 2, False)],
        3: [("car", None, False)],
    }
    assert same_box(scan.boxes[1][0].box, pixels(0.2, 0.1, 0.2, 0.2))


def test_a_video_exported_as_cvat_video_reads_back_with_its_tracks(stack, tmp_path, video_project):
    pid, _frames = video_project
    out = tmp_path / "cvat"
    assert (
        export(stack, pid, out, annotation_type="detection", format="cvat_video", video=VIDEO).state == "done"
    )
    assert "images/frame_000003.jpg" in files_of(out)
    scan = scan_cvat_video(out / "annotations.xml")
    assert (scan.video, scan.frames, scan.size) == ("clip.mp4", 4, BOX_SIZE)
    found = {
        position: [(box.name, box.track, box.held) for box in boxes] for position, boxes in scan.boxes.items()
    }
    assert found == {  # the bus is on one frame only: it reads back as a box alone
        0: [("car", 1, False)],
        1: [("car", 1, True)],
        2: [("car", 1, False), ("bus", None, False)],
        3: [("car", None, False)],
    }
    assert same_box(scan.boxes[2][1].box, pixels(0.5, 0.5, 0.3, 0.3))
