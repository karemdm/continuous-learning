"""Tests of export.plan."""

import json
import random
import threading
from pathlib import Path, PurePosixPath

import pytest

from continuous_learning.core.errors_data import BoxFormatUnknown, ExportFolderNotEmpty, NothingToExport
from continuous_learning.core.errors_jobs import TaskNotFound
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.export import dataset_export as module
from continuous_learning.data.export import files as export_files
from continuous_learning.data.export.dataset_export import submit_export
from continuous_learning.data.export.plan import (
    ExportOptions,
    Namer,
    image_file_name,
    plan_export,
    safe_name,
)
from continuous_learning.data.importing import jobs
from continuous_learning.data.importing.classification.labeled_folder import ROOT, scan_folder
from continuous_learning.data.importing.classification.labeled_import import submit_import_labeled
from continuous_learning.data.importing.classification.labeled_names import NEW
from continuous_learning.data.importing.classification.labeled_plan import ClassChoice
from continuous_learning.data.importing.detection.box_import import submit_import_boxes
from continuous_learning.data.importing.detection.box_plan import scan_boxes
from continuous_learning.data.media.image_collect import check_folder
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.labels import Labels
from continuous_learning.projects.classes import Classes
from continuous_learning.projects.image_records import ImageRecord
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


def kept_to_measure(stack, source):
    """Give the image without a class of ``source`` a class kept to measure (Trinca)."""
    projects, images, labels, *_ = stack
    loose = next(record.id for record, entry in labels.list_images(source, "all", 0, 10)[1] if entry is None)
    trinca = next(item.id for item in projects.get(source).classes if item.name == "Trinca")
    labels.import_reference(source, loose, trinca, "measure_some")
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


@pytest.fixture
def boxes_source(stack, tmp_path, make_image):
    """A detection project made from a YOLO folder with three classes; the second image is complete."""
    expected = build_yolo(tmp_path / "yolo", make_image)
    pid = new_project(stack, "Boxes")
    import_boxes(stack, pid, tmp_path / "yolo", "yolo")
    return pid, expected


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
    real = export_files._copy_file

    def slow(written, source, target, upright=False):
        started.set()
        assert gate.wait(WAIT)
        real(written, source, target, upright)

    monkeypatch.setattr(export_files, "_copy_file", slow)
    options = ExportOptions(annotation_type="detection", format="yolo")
    job = submit_export(scheduler, images, labels, pid, tmp_path / "out", options)
    assert started.wait(WAIT)
    scheduler.cancel(job.id)
    gate.set()
    done = scheduler.wait(job.id, WAIT)
    assert done.state == "cancelled" or done.result["cancelled"]
    assert not (tmp_path / "out").exists()
