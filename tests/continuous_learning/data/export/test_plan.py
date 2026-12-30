"""Tests of export.plan."""

import json
import threading
from pathlib import PurePosixPath

import pytest
from tests.continuous_learning.data.conftest import plan_export
from tests.continuous_learning.data.export.conftest import (
    NAMES,
    WAIT,
    build_yolo,
    export,
    import_boxes,
    import_dataset,
    new_project,
    record,
)

from continuous_learning.core.errors_data import ExportFolderNotEmpty, ExportFormatType, NothingToExport
from continuous_learning.core.errors_jobs import TaskNotFound
from continuous_learning.data.export import dataset_export as module
from continuous_learning.data.export import files as export_files
from continuous_learning.data.export.dataset_export import submit_export
from continuous_learning.data.export.plan import (
    ExportOptions,
    Namer,
    examples,
    export_args,
    image_file_name,
    options_of,
    safe_name,
)
from continuous_learning.data.importing.classification.labeled_folder import ROOT
from continuous_learning.data.importing.classification.labeled_names import NEW
from continuous_learning.data.importing.classification.labeled_plan import ClassChoice
from continuous_learning.data.importing.detection.box_import import submit_import_boxes
from continuous_learning.data.importing.detection.box_plan import scan_boxes
from continuous_learning.labeling.classes.summaries import ClassImport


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


def kept_to_measure(stack, source):
    """Give the image without a class of ``source`` a class kept to measure (Trinca)."""
    projects, images, labels, *_ = stack
    loose = next(record.id for record, entry in labels.list_images(source, "all", 0, 10)[1] if entry is None)
    trinca = next(item.id for item in projects.get(source).classes if item.name == "Trinca")
    labels.import_references(source, [ClassImport(loose, trinca)], "measure_some")
    return loose


def test_every_scope_counts_the_images_kept_to_measure_it_leaves_out(stack, source):
    projects, images, labels, *_ = stack
    loose = kept_to_measure(stack, source)
    plan = plan_export(images, labels, source, ExportOptions(scope="labeled"))
    assert len(plan.items) == 5 and plan.held_back == 1 and loose not in {i.record.id for i in plan.items}
    everything = plan_export(images, labels, source, ExportOptions())
    assert everything.held_back == 1 and loose not in {i.record.id for i in everything.items}
    assert not any("_unlabeled" in i.image.target.as_posix() for i in everything.items)  # not as unlabeled
    chosen = plan_export(
        images, labels, source, ExportOptions(scope="selected", ids=(loose, *plan.items[0].record.id.split()))
    )
    assert chosen.held_back == 1 and [i.record.id for i in chosen.items] == [plan.items[0].record.id]


def test_the_images_kept_to_measure_go_apart_in_class_folders_when_asked(stack, source):
    projects, images, labels, *_ = stack
    loose = kept_to_measure(stack, source)
    for scope in ("labeled", "all"):
        plan = plan_export(images, labels, source, ExportOptions(scope=scope, include_reference=True))
        item = next(item for item in plan.items if item.record.id == loose)
        assert plan.held_back == 0 and len(plan.items) == 6
        assert item.image.target.as_posix() == "reference/Trinca/0.jpg" and item.reference is not None
    flat = plan_export(images, labels, source, ExportOptions("labeled", "csv", include_reference=True))
    item = next(item for item in flat.items if item.record.id == loose)
    assert item.image.target.parent.as_posix() == "images" and item.class_id is None


def test_the_manifest_and_the_result_say_how_many_images_kept_to_measure_were_left_out(
    stack, source, tmp_path
):
    kept_to_measure(stack, source)
    ended = export(stack, source, tmp_path / "out", scope="labeled")
    assert ended.result["counts"]["kept_to_measure_left_out"] == 1 and ended.result["counts"]["images"] == 5
    manifest = json.loads((tmp_path / "out" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["counts"]["kept_to_measure_left_out"] == 1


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


def test_safe_name_never_gives_a_dot_name_a_separator_or_an_invisible_character():
    assert safe_name("..", "c001") == "c001" and safe_name(".", "c001") == "c001"
    assert safe_name("../../x", "c") == ".._.._x"
    assert "/" not in safe_name(r"a/b\c", "c")
    assert safe_name("a\u202eb\u200bc", "c") == "a_b_c"
    assert safe_name("Ac\u0327a\u0303o", "c") == "Ação"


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


# ---------- boxes: COCO, YOLO and CVAT XML ----------


@pytest.fixture
def boxes_source(stack, tmp_path, make_image):
    """A detection project made from a YOLO folder with three classes; the second image is complete."""
    expected = build_yolo(tmp_path / "yolo", make_image, unlabeled=True)
    pid = new_project(stack, "Boxes")
    import_boxes(stack, pid, tmp_path / "yolo", "yolo")
    return pid, expected


def import_kept_to_measure(stack, root, pid, purpose):
    """Import the YOLO folder ``root`` into ``pid``, keeping its boxes to measure as ``purpose`` says."""
    projects, images, labels, classes, scheduler = stack
    choices = [ClassChoice(name, NEW) for name in NAMES]
    job = submit_import_boxes(
        scheduler,
        images,
        labels,
        classes,
        pid,
        scan_boxes(root, "yolo"),
        choices,
        False,
        {},
        purpose=purpose,
        per_class=1,
    )
    assert scheduler.wait(job.id, WAIT).state == "done"


def test_images_whose_boxes_are_all_kept_to_measure_are_exported_only_when_asked(stack, tmp_path, make_image):
    build_yolo(tmp_path / "src", make_image, 4)
    pid = new_project(stack, "Reference")
    import_kept_to_measure(stack, tmp_path / "src", pid, "measure_all")
    _, images, labels, _, _ = stack
    for scope in ("all", "labeled"):
        with pytest.raises(NothingToExport):
            plan_export(images, labels, pid, ExportOptions(scope, annotation_type="detection", format="coco"))
    asked = ExportOptions(annotation_type="detection", format="yolo", include_reference=True)
    plan = plan_export(images, labels, pid, asked)
    assert len(plan.items) == 4 and all(item.measure for item in plan.items) and plan.held_back == 0
    assert sum(len(item.boxes) for item in plan.items) > 0


def test_an_export_of_boxes_leaves_the_images_kept_to_measure_out_and_counts_them(
    stack, tmp_path, make_image
):
    build_yolo(tmp_path / "src", make_image, 6)
    pid = new_project(stack, "Some")
    import_kept_to_measure(stack, tmp_path / "src", pid, "teach_some")
    _, images, labels, _, _ = stack
    plan = plan_export(images, labels, pid, ExportOptions(annotation_type="detection", format="yolo"))
    assert plan.held_back > 0 and len(plan.items) + plan.held_back == 6
    assert all(item.labeled and not item.measure for item in plan.items)
    done = export(stack, pid, tmp_path / "out", annotation_type="detection", format="yolo")
    manifest = json.loads((tmp_path / "out" / "manifest.json").read_text(encoding="utf-8"))
    assert done.result["counts"]["kept_to_measure_left_out"] == plan.held_back
    assert (
        manifest["counts"]["unlabeled"] == 0
        and len(list((tmp_path / "out" / "images").iterdir())) == 6 - plan.held_back
    )


def test_an_export_of_boxes_needs_a_known_format_and_a_type_of_boxes(stack, tmp_path, boxes_source):
    pid, _ = boxes_source
    _, images, labels, _, _ = stack
    with pytest.raises(ExportFormatType):
        plan_export(images, labels, pid, ExportOptions(annotation_type="detection", format="pascal"))
    with pytest.raises(ExportFormatType):
        plan_export(images, labels, pid, ExportOptions(annotation_type="detection"))
    assert not (tmp_path / "out").exists()


def test_a_cancelled_export_of_boxes_leaves_nothing(stack, tmp_path, boxes_source, monkeypatch):
    pid, _ = boxes_source
    _, images, labels, _, scheduler = stack
    started, gate = threading.Event(), threading.Event()
    real = export_files._copy_file

    def slow(created, source, target, upright=False):
        started.set()
        assert gate.wait(WAIT)
        real(created, source, target, upright)

    monkeypatch.setattr(export_files, "_copy_file", slow)
    monkeypatch.setattr(export_files, "COPY_ROUND", 1)  # one image a round: the cancel comes between
    options = ExportOptions(annotation_type="detection", format="yolo")
    job = submit_export(scheduler, images, labels, pid, tmp_path / "out", options)
    assert started.wait(WAIT)
    scheduler.cancel(job.id)
    gate.set()
    done = scheduler.wait(job.id, WAIT)
    assert done.state == "cancelled" or done.result["cancelled"]
    assert not (tmp_path / "out").exists()


def test_the_options_of_an_export_read_back_from_json_as_they_were(tmp_path):
    chosen = ExportOptions(scope="selected", ids=("a", "b"), task=2, format="coco")
    asked = json.loads(json.dumps(export_args("p0001", tmp_path, chosen)))
    assert asked["project_id"] == "p0001" and asked["folder"] == str(tmp_path)
    assert options_of(ExportOptions, asked["options"]) == chosen


def test_a_training_set_keeps_only_the_objects_learning_learns_from():
    drawn = {"kind": "box", "class": "c1", "source": "human"}
    chosen = {"kind": "box", "class": "c1", "source": "accepted_batch", "use_as_example": True}
    guess = {"kind": "box", "class": "c1", "source": "accepted_batch"}
    polygon = {"kind": "polygon", "class": "c1", "source": "accepted_batch"}
    assert examples([drawn, chosen, polygon], True) == ([drawn, chosen, polygon], True)
    assert examples([drawn, guess], True) == ([drawn], False)  # its object would become background
