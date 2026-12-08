import csv
import json
import random
import threading
from collections import Counter
from pathlib import Path, PurePosixPath

import pytest

from continuous_learning.core.errors import (
    BoxFormatUnknown,
    ExportFolderInsideWorkspace,
    ExportFolderNotEmpty,
    ExportFolderNotWritable,
    ExportParentNotFound,
    FolderNotFound,
    NothingToExport,
    ProjectBusy,
    TaskNotFound,
)
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.export import dataset_export as module
from continuous_learning.data.export.dataset_export import (
    ExportOptions,
    Namer,
    check_export_folder,
    image_file_name,
    plan_export,
    safe_name,
    submit_export,
)
from continuous_learning.data.importing import jobs
from continuous_learning.data.importing.box_import import scan_boxes, submit_import_boxes
from continuous_learning.data.importing.labeled_csv import scan_csv
from continuous_learning.data.importing.labeled_folder import FILE, ROOT, scan_folder
from continuous_learning.data.importing.labeled_import import (
    NEW,
    UNLABELED,
    ClassChoice,
    build_preview,
    submit_import_labeled,
)
from continuous_learning.data.media.images import Candidate, ImageRecord, Images, check_folder, hash_file
from continuous_learning.labeling.boxes.boxes import BoxInput
from continuous_learning.labeling.classes.constants import HUMAN
from continuous_learning.labeling.labels import Labels
from continuous_learning.projects.classes import Classes
from continuous_learning.projects.projects import Projects
from continuous_learning.projects.tasks import Tasks

WAIT = 20


@pytest.fixture
def workspace(tmp_path):
    with Workspace.open(tmp_path / "ws") as opened:
        yield opened


@pytest.fixture
def stack(workspace):
    projects = Projects(workspace)
    images = Images(projects)
    labels = Labels(projects, images)
    images.add_removal_listener(labels.discard)
    classes = Classes(projects, labels.count_class)
    scheduler = Scheduler(workspace)
    scheduler.start()
    yield projects, images, labels, classes, scheduler
    scheduler.shutdown()


def record(name, extension=".jpg", image_id="0123456789abcdef"):
    return ImageRecord(image_id, name, (), extension, "x", 1, 1, 1, "2026", "g")


def import_dataset(stack, project_name, root, anchor, level, mapping, masks=True):
    """Import class folders into a new project; ``mapping`` is folder name -> class name."""
    projects, images, labels, classes, scheduler = stack
    project = projects.create(project_name)
    found = scan_folder(check_folder(str(root)), anchor, level)
    choices = [ClassChoice(name, NEW, new_name=target) for name, target in mapping.items()]
    job = submit_import_labeled(
        scheduler, images, labels, classes, project.id, found.scan, choices, False, masks, {}
    )
    assert scheduler.wait(job.id, WAIT).state == "done"
    return project.id


@pytest.fixture
def source(stack, tmp_path, dataset):
    """A project with 3 Crack, 2 Free (with masks) and 1 image without a class."""
    root = dataset.build(tmp_path / "src", {"Crack": 3, "Free": 2}, masks=True)
    pid = import_dataset(stack, "Tiles", root, ROOT, 1, {"Crack": "Trinca", "Free": "Sem defeito"})
    extra = tmp_path / "extra"
    dataset.build(extra, {"loose": 1})
    found = scan_folder(check_folder(str(extra)), ROOT, 1)
    projects, images, labels, classes, scheduler = stack
    images.ingest(pid, found.scan.candidates)
    return pid


def export(stack, pid, folder, **options):
    projects, images, labels, classes, scheduler = stack
    job = submit_export(scheduler, images, labels, pid, folder, ExportOptions(**options))
    return scheduler.wait(job.id, WAIT)


def test_safe_name_replaces_what_windows_forbids():
    assert safe_name('a<b>c:d"e/f\\g|h?i*j', "x") == "a_b_c_d_e_f_g_h_i_j"
    assert safe_name("name. ", "x") == "name" and safe_name("   ", "fallback") == "fallback"
    assert safe_name("CON", "x") == "_CON" and safe_name("nul.txt", "x") == "_nul.txt"
    assert safe_name("x" * 300, "x", 10) == "x" * 10 and safe_name("Sem defeito", "x") == "Sem defeito"


def test_image_file_name_keeps_the_name_and_fixes_the_extension():
    assert image_file_name(record("Photo.JPG")) == "Photo.JPG"
    assert image_file_name(record("a.jpeg")) == "a.jpeg"
    assert image_file_name(record("a.tif", ".tiff")) == "a.tif"
    assert image_file_name(record("a.jpg", ".png")) == "a.png"  # a PNG that was named .jpg
    assert (
        image_file_name(record("v1.2", ".png")) == "v1.2.png"
        and image_file_name(record("noext")) == "noext.jpg"
    )
    assert image_file_name(record("bad:name?.png", ".png")) == "bad_name_.png"
    assert image_file_name(record("...", ".png")) == "0123456789abcdef.png"


def test_namer_resolves_clashes_with_a_suffix_ignoring_case_per_folder():
    namer = Namer()
    assert namer.unique("a", "x.jpg") == "x.jpg"
    assert namer.unique("a", "X.jpg") == "X_2.jpg" and namer.unique("a", "x.jpg") == "x_3.jpg"
    assert namer.unique("b", "x.jpg") == "x.jpg"


def test_the_plan_puts_each_image_in_the_folder_of_its_class(stack, source):
    projects, images, labels, *_ = stack
    plan = plan_export(images, labels, source, ExportOptions(include_masks=True))
    targets = [item.image.target.as_posix() for item in plan.items]
    assert sorted(targets) == sorted(
        [f"images/Trinca/{n}.jpg" for n in range(3)]
        + [f"images/Sem defeito/{n}.jpg" for n in range(2)]
        + ["images/_unlabeled/0.jpg"]
    )
    masks = {item.masks[0].target.as_posix() for item in plan.items if item.masks}
    assert masks == {f"masks/Trinca/{n}.png" for n in range(3)} | {
        f"masks/Sem defeito/{n}.png" for n in range(2)
    }
    assert all(item.image.source.is_file() for item in plan.items)


def test_scopes_labeled_and_selected_and_layout_csv(stack, source):
    projects, images, labels, *_ = stack
    labeled = plan_export(images, labels, source, ExportOptions(scope="labeled", layout="csv"))
    assert len(labeled.items) == 5 and all(item.class_id for item in labeled.items)
    names = {item.image.target.as_posix() for item in labeled.items}
    assert len(names) == 5 and all(PurePosixPath(name).parent.as_posix() == "images" for name in names)
    assert names >= {"images/0.jpg", "images/0_2.jpg", "images/1.jpg"}  # the same name twice gets a suffix
    ids = tuple(list(images.load(source))[:2])
    chosen = plan_export(images, labels, source, ExportOptions(scope="selected", ids=(*ids, "f" * 16)))
    assert [item.record.id for item in chosen.items] == list(ids)
    with pytest.raises(NothingToExport):
        plan_export(images, labels, source, ExportOptions(scope="selected", ids=("f" * 16,)))


def test_a_project_without_labels_has_nothing_to_export_as_labeled(stack, tmp_path, dataset):
    projects, images, labels, *_ = stack
    pid = projects.create("Empty").id
    with pytest.raises(NothingToExport):
        plan_export(images, labels, pid, ExportOptions(scope="labeled"))


def test_class_names_that_sanitize_alike_get_distinct_folders(stack, tmp_path, dataset):
    projects, images, labels, classes, _ = stack
    root = dataset.build(tmp_path / "ds", {"a": 1, "b": 1, "c": 1})
    pid = import_dataset(stack, "Odd", root, ROOT, 1, {"a": "Cat/Dog", "b": "Cat?Dog", "c": "_unlabeled"})
    plan = plan_export(images, labels, pid, ExportOptions())
    folders = sorted(item.image.target.parent.name for item in plan.items)
    assert folders == ["Cat_Dog", "Cat_Dog_2", "_unlabeled"]


def test_the_export_folder_must_be_new_or_empty_and_outside_the_workspace(tmp_path, workspace):
    new = check_export_folder(str(tmp_path / "out"), workspace.root)
    assert new == (tmp_path / "out").resolve()
    (tmp_path / "empty").mkdir()
    assert check_export_folder(str(tmp_path / "empty"), workspace.root).is_dir()
    (tmp_path / "full").mkdir()
    (tmp_path / "full" / "x.txt").write_text("x", encoding="utf-8")
    with pytest.raises(ExportFolderNotEmpty):
        check_export_folder(str(tmp_path / "full"), workspace.root)
    with pytest.raises(FolderNotFound):
        check_export_folder(str(tmp_path / "full" / "x.txt"), workspace.root)
    with pytest.raises(ExportParentNotFound) as caught:
        check_export_folder(str(tmp_path / "nope" / "out"), workspace.root)
    assert caught.value.params["path"] == str(tmp_path / "nope" / "out")
    assert caught.value.params["parent"] == str((tmp_path / "nope").resolve())
    with pytest.raises(ExportFolderInsideWorkspace):
        check_export_folder(str(workspace.root / "projects" / "out"), workspace.root)
    with pytest.raises(ExportFolderInsideWorkspace):
        check_export_folder(str(workspace.root), workspace.root)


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


def test_the_class_kept_to_measure_has_its_own_column_in_the_csv(stack, source, tmp_path):
    """Issue #804: an image with only a reference class went to _unlabeled with no class at all."""
    projects, images, labels, *_ = stack
    loose = next(record.id for record, entry in labels.list_images(source, "all", 0, 10)[1] if entry is None)
    trinca = next(item.id for item in projects.get(source).classes if item.name == "Trinca")
    labels.import_reference(source, loose, trinca, "measure_some")
    out = tmp_path / "out"
    assert export(stack, source, out).state == "done"
    raw = (out / "labels.csv").read_bytes().splitlines()[0][3:]
    assert raw == b"image_id,file,class_id,class_name,source,reference_class"
    rows = {
        row["image_id"]: row
        for row in csv.DictReader((out / "labels.csv").open(encoding="utf-8-sig", newline=""))
    }
    assert rows[loose]["class_name"] == "" and rows[loose]["reference_class"] == "Trinca"
    assert sum(1 for row in rows.values() if row["reference_class"]) == 1
    assert (out / rows[loose]["file"]).is_file()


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


def test_a_folder_that_got_files_after_the_check_is_refused_and_nothing_is_overwritten(
    stack, source, tmp_path
):
    out = tmp_path / "late"
    out.mkdir()
    projects, images, labels, *_ = stack
    plan = plan_export(images, labels, source, ExportOptions())
    (out / "keep.txt").write_text("mine", encoding="utf-8")
    with pytest.raises(ExportFolderNotEmpty):
        module._export(plan, out, None)
    assert (out / "keep.txt").read_text(encoding="utf-8") == "mine" and len(list(out.iterdir())) == 1
    assert projects.busy_reason(source) is None


def test_a_cancel_removes_everything_the_export_created(stack, source, tmp_path, monkeypatch):
    projects, images, labels, classes, scheduler = stack
    out = tmp_path / "cancelled"
    reached, gate = threading.Event(), threading.Event()
    real = module._copy_file
    calls = []

    def slow(written, src, target):
        calls.append(target)
        if len(calls) == 3:
            reached.set()
            assert gate.wait(WAIT)
        real(written, src, target)

    monkeypatch.setattr(module, "_copy_file", slow)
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
    real = module._copy_file
    calls = []

    def slow(written, src, target):
        calls.append(target)
        if len(calls) == 2:
            reached.set()
            assert gate.wait(WAIT)
        real(written, src, target)

    monkeypatch.setattr(module, "_copy_file", slow)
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
        (OSError(5, "io"), "write_failed"),
    ],
)
def test_a_disk_failure_stops_the_export_and_removes_what_was_written(
    stack, source, tmp_path, monkeypatch, failure, expected
):
    out = tmp_path / "broken"
    real = module.shutil.copyfileobj
    calls = []

    def fail(reader, writer, size):
        calls.append(1)
        if len(calls) == 3:
            raise failure
        real(reader, writer, size)

    monkeypatch.setattr(module.shutil, "copyfileobj", fail)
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
    real = module.Path.mkdir

    def refuse(self, *args, **kwargs):
        if self.name == "nope":
            raise PermissionError
        return real(self, *args, **kwargs)

    monkeypatch.setattr(module.Path, "mkdir", refuse)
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


def test_safe_name_never_gives_a_dot_name_a_separator_or_an_invisible_character():
    assert safe_name("..", "c001") == "c001" and safe_name(".", "c001") == "c001"
    assert safe_name("../../x", "c") == ".._.._x"
    assert "/" not in safe_name(r"a/b\c", "c")
    assert safe_name("a\u202eb\u200bc", "c") == "a_b_c"
    assert safe_name("Ac\u0327a\u0303o", "c") == "Ação"


def test_a_folder_the_program_may_not_create_is_refused_before_the_job(tmp_path, workspace, monkeypatch):
    real = module.Path.mkdir

    def refuse(self, *args, **kwargs):
        if self.name == "locked":
            raise PermissionError(13, "denied")
        return real(self, *args, **kwargs)

    monkeypatch.setattr(module.Path, "mkdir", refuse)
    with pytest.raises(ExportFolderNotWritable) as caught:
        check_export_folder(str(tmp_path / "locked"), workspace.root)
    assert caught.value.params["path"] == str(tmp_path / "locked")
    assert not (tmp_path / "locked").exists()


def test_an_empty_folder_that_cannot_be_written_in_is_refused(tmp_path, workspace, monkeypatch):
    (tmp_path / "empty").mkdir()

    def refuse(*args, **kwargs):
        raise PermissionError(13, "denied")

    monkeypatch.setattr(module.tempfile, "TemporaryFile", refuse)
    with pytest.raises(ExportFolderNotWritable):
        check_export_folder(str(tmp_path / "empty"), workspace.root)


def test_another_failure_while_probing_is_left_to_the_job(tmp_path, workspace, monkeypatch):
    (tmp_path / "empty").mkdir()

    def fail(*args, **kwargs):
        raise OSError(5, "io")

    monkeypatch.setattr(module.tempfile, "TemporaryFile", fail)
    assert check_export_folder(str(tmp_path / "empty"), workspace.root).is_dir()


def test_a_file_another_program_has_open_is_still_a_write_failure(stack, source, tmp_path, monkeypatch):
    def busy(reader, writer, size):
        error = PermissionError(13, "in use")
        error.winerror = 32
        raise error

    monkeypatch.setattr(module.shutil, "copyfileobj", busy)
    ended = export(stack, source, tmp_path / "busy")
    assert ended.state == "failed" and ended.error_code == "write_failed"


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


@pytest.fixture
def two_tasks(stack, tmp_path, dataset):
    """A project with Task 1 (3 images, jobs of 2) and "Field" (2 images), and one label in each."""
    projects, images, labels, classes, scheduler = stack
    tasks = Tasks(projects, images)
    pid = projects.create("Tiles").id
    classes.add(pid, "Crack")
    for name, count, size in (("one", 3, 2), ("two", 2, None)):
        folder = dataset.build(tmp_path / name, {"x": count})
        target = tasks.target(pid, "Field" if name == "two" else None, size)
        job = jobs.submit_import_folder(scheduler, images, pid, check_folder(str(folder)), target=target)
        assert scheduler.wait(job.id, WAIT).state == "done"
    first, second = tasks.load(pid)
    labels.set_class(pid, first.images[0], "c001", 0)
    labels.set_class(pid, second.images[1], "c001", 0)
    return pid, tasks, first, second


def test_an_export_can_be_limited_to_one_task(stack, tmp_path, two_tasks):
    projects, images, labels, classes, scheduler = stack
    pid, tasks, first, second = two_tasks
    plan = plan_export(images, labels, pid, ExportOptions(task=second.id), tasks)
    assert [item.record.id for item in plan.items] == list(second.images)
    assert [item.task for item in plan.items] == [second.id, second.id]
    assert [(t.id, t.name) for t in plan.tasks] == [(second.id, "Field")]
    scoped = plan_export(images, labels, pid, ExportOptions(task=first.id, scope="labeled"), tasks)
    assert [item.record.id for item in scoped.items] == [first.images[0]]
    everything = plan_export(images, labels, pid, ExportOptions(), tasks)
    assert len(everything.items) == 5 and [t.id for t in everything.tasks] == [first.id, second.id]
    with pytest.raises(TaskNotFound):
        plan_export(images, labels, pid, ExportOptions(task=9), tasks)
    with pytest.raises(NothingToExport):
        plan_export(images, labels, pid, ExportOptions(task=second.id, scope="selected"), tasks)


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

BOX_SIZE = (97, 53)  # odd sizes, so the pixel coordinates are never round numbers
NAMES = ["Crack", "Free", "Blow"]


def relative_boxes(seed):
    """Boxes with six decimals, as the label store keeps them (``[x, y, w, h]``)."""
    rng = random.Random(seed)
    return [
        (
            rng.randrange(3),
            tuple(round(rng.uniform(0.0, 0.7), 6) for _ in range(2))
            + tuple(round(rng.uniform(0.06, 0.25), 6) for _ in range(2)),
        )
        for _ in range(rng.randrange(1, 4))
    ]


def build_yolo(root, make_image, count=6):
    """A YOLO folder: ``count`` images with random boxes, one with an empty label file, one with no label."""
    expected = {}
    for number in range(count):
        name = f"img{number}"
        make_image(root / "images" / f"{name}.jpg", seed=number + 1, size=BOX_SIZE)
        boxes = [] if number == 1 else relative_boxes(number)
        lines = [f"{c} {x + w / 2:.7f} {y + h / 2:.7f} {w:.6f} {h:.6f}" for c, (x, y, w, h) in boxes]
        (root / "labels").mkdir(exist_ok=True)
        (root / "labels" / f"{name}.txt").write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")
        expected[f"{name}.jpg"] = sorted((NAMES[c], tuple(box)) for c, box in boxes)
    make_image(root / "images" / "nolabel.jpg", seed=99, size=BOX_SIZE)  # no label file: not imported
    (root / "classes.txt").write_text("".join(f"{name}\n" for name in NAMES), encoding="utf-8")
    return expected


def new_project(stack, name):
    projects, _, _, classes, _ = stack
    return projects.create(name, types=["detection"]).id


def import_boxes(stack, pid, path, annotation_format, **options):
    projects, images, labels, classes, scheduler = stack
    files = {"coco": "annotations.json", "cvat": "annotations.xml"}
    source = Path(path) / files[annotation_format] if annotation_format in files else Path(path)
    scan = scan_boxes(source, annotation_format)
    choices = [ClassChoice(name, NEW) for name in {box.name for item in scan.images for box in item.boxes}]
    job = submit_import_boxes(
        scheduler, images, labels, classes, pid, scan, choices, False, {}, purpose="teach_all", **options
    )
    assert scheduler.wait(job.id, WAIT).state == "done"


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


@pytest.mark.parametrize("annotation_format", ["coco", "yolo", "cvat"])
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


def test_the_files_of_each_format_are_where_the_import_looks_for_them(stack, tmp_path, boxes_source):
    pid, _ = boxes_source
    listed = {}
    for annotation_format in ("coco", "yolo", "cvat"):
        folder = tmp_path / f"out_{annotation_format}"
        export(stack, pid, folder, annotation_type="detection", format=annotation_format)
        listed[annotation_format] = sorted(
            item.relative_to(folder).as_posix() for item in folder.rglob("*") if item.is_file()
        )
    images = [f"images/img{number}.jpg" for number in range(6)]
    assert listed["coco"] == ["annotations.json", *images, "manifest.json"]
    assert listed["cvat"] == ["annotations.xml", *images, "manifest.json"]
    assert listed["yolo"] == [
        "classes.txt",
        "data.yaml",
        *images,
        *(f"labels/img{number}.txt" for number in range(6)),
        "manifest.json",
    ]
    assert (tmp_path / "out_yolo" / "labels" / "img1.txt").read_text(encoding="utf-8") == ""  # complete
    names = "".join(f"{item.name}\n" for item in stack[0].get(pid).classes_of("detection"))
    assert (tmp_path / "out_yolo" / "classes.txt").read_text(encoding="utf-8") == names


def test_an_unlabeled_image_is_exported_but_has_no_label(stack, tmp_path, boxes_source, make_image):
    pid, _ = boxes_source
    extra = make_image(tmp_path / "extra" / "extra.jpg", seed=500, size=BOX_SIZE)
    stack[1].ingest(pid, [Candidate(extra, "extra.jpg", str(extra.parent))])
    export(stack, pid, tmp_path / "all", annotation_type="detection", format="yolo")
    assert (tmp_path / "all" / "images" / "extra.jpg").is_file() and not (
        tmp_path / "all" / "labels" / "extra.txt"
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


def test_reference_boxes_are_never_exported(stack, tmp_path, make_image):
    root = tmp_path / "src"
    build_yolo(root, make_image, 4)
    pid = new_project(stack, "Reference")
    projects, images, labels, classes, scheduler = stack
    scan = scan_boxes(root, "yolo")
    choices = [ClassChoice(name, NEW) for name in NAMES]
    job = submit_import_boxes(
        scheduler, images, labels, classes, pid, scan, choices, False, {}, purpose="measure_all"
    )
    assert scheduler.wait(job.id, WAIT).state == "done"
    with pytest.raises(NothingToExport):
        plan_export(
            images, labels, pid, ExportOptions(scope="labeled", annotation_type="detection", format="coco")
        )
    done = export(stack, pid, tmp_path / "out", annotation_type="detection", format="coco")
    assert done.result["counts"]["boxes"] == 0 and done.result["counts"]["labeled"] == 0
    assert (
        json.loads((tmp_path / "out" / "annotations.json").read_text(encoding="utf-8"))["annotations"] == []
    )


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
    """The reference is for the images that have no box of their own; the manifest counts follow (#692)."""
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


def test_an_export_of_boxes_needs_a_known_format_and_a_type_of_boxes(stack, tmp_path, boxes_source):
    pid, _ = boxes_source
    _, images, labels, _, _ = stack
    with pytest.raises(BoxFormatUnknown):
        plan_export(images, labels, pid, ExportOptions(annotation_type="detection", format="pascal"))
    with pytest.raises(BoxFormatUnknown):
        plan_export(images, labels, pid, ExportOptions(annotation_type="detection"))
    assert not (tmp_path / "out").exists()


def test_a_cancelled_export_of_boxes_leaves_nothing(stack, tmp_path, boxes_source, monkeypatch):
    pid, _ = boxes_source
    _, images, labels, _, scheduler = stack
    started, gate = threading.Event(), threading.Event()
    real = module._copy_file

    def slow(written, source, target):
        started.set()
        assert gate.wait(WAIT)
        real(written, source, target)

    monkeypatch.setattr(module, "_copy_file", slow)
    options = ExportOptions(annotation_type="detection", format="yolo")
    job = submit_export(scheduler, images, labels, pid, tmp_path / "out", options)
    assert started.wait(WAIT)
    scheduler.cancel(job.id)
    gate.set()
    done = scheduler.wait(job.id, WAIT)
    assert done.state == "cancelled" or done.result["cancelled"]
    assert not (tmp_path / "out").exists()


def test_a_failure_while_writing_the_annotations_removes_what_was_written(
    stack, tmp_path, boxes_source, monkeypatch
):
    pid, _ = boxes_source
    _, images, labels, _, scheduler = stack
    monkeypatch.setattr(module.box_formats, "yolo_yaml", lambda classes: 1 / 0)
    done = export(stack, pid, tmp_path / "out", annotation_type="detection", format="yolo")
    assert done.state == "failed" and not (tmp_path / "out").exists()
