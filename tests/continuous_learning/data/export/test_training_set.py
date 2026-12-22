"""Tests of export.training_set."""

import csv
import hashlib
import json

import numpy as np
import pytest
from PIL import Image

from continuous_learning.core.errors_data import (
    ExportFolderNotEmpty,
    ExportOutputFormat,
    NothingToExport,
    TrainingSetFormat,
)
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.export.split import TEST, SplitOptions
from continuous_learning.data.export.training_manifest import part_of
from continuous_learning.data.export.training_set import (
    plan_training_set,
    submit_training_export,
    training_options,
    write_training_set,
)
from continuous_learning.data.importing.classification.labeled_csv import scan_csv
from continuous_learning.data.importing.classification.labeled_folder import ROOT, scan_folder
from continuous_learning.data.importing.classification.labeled_import import submit_import_labeled
from continuous_learning.data.importing.classification.labeled_names import NEW
from continuous_learning.data.importing.classification.labeled_plan import ClassChoice
from continuous_learning.data.importing.reference_split import TEACH_SOME
from continuous_learning.data.media.image_collect import check_folder
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.labels import Labels
from continuous_learning.projects.classes import Classes
from continuous_learning.projects.projects import Projects

WAIT = 20
CLASSIFICATION = "classification"


@pytest.fixture
def stack(tmp_path):
    with Workspace.open(tmp_path / "ws") as workspace:
        projects = Projects(workspace)
        images = Images(projects)
        labels = Labels(projects, images)
        classes = Classes(projects, labels.count_class)
        scheduler = Scheduler(workspace)
        scheduler.start()
        yield projects, images, labels, classes, scheduler
        scheduler.shutdown()


def import_folders(stack, root, name="Tiles", per_class=None):
    """Import class folders; with ``per_class``, the rest of each class is kept to measure."""
    projects, images, labels, classes, scheduler = stack
    project = projects.create(name)
    found = scan_folder(check_folder(str(root)), ROOT, 1)
    choices = [ClassChoice(key, NEW) for key in sorted({key for key in found.scan.keys if key})]
    extra = {} if per_class is None else {"purpose": TEACH_SOME, "per_class": per_class, "seed": 1}
    job = submit_import_labeled(
        scheduler, images, labels, classes, project.id, found.scan, choices, False, False, {}, **extra
    )
    assert scheduler.wait(job.id, WAIT).state == "done"
    return project.id


def export(stack, pid, out, options):
    _, images, labels, _, scheduler = stack
    job = submit_training_export(scheduler, images, labels, pid, out, CLASSIFICATION, options)
    done = scheduler.wait(job.id, WAIT)
    assert done.state == "done", (done.error_code, done.error_params)
    return done.result


def files_of(root):
    return {
        path.relative_to(root).as_posix(): path.read_bytes() for path in root.rglob("*") if path.is_file()
    }


def test_each_part_is_a_folder_of_class_folders_with_a_manifest(stack, tmp_path, dataset):
    pid = import_folders(stack, dataset.build(tmp_path / "src", {"Crack": 10, "Free": 10}))
    out = tmp_path / "out"
    result = export(stack, pid, out, SplitOptions(seed=4))
    assert result["layout"] == "training_set" and result["counts"]["images"] == 20
    assert [result["counts"][part] for part in ("train", "val", "test")] == [14, 3, 3]
    assert sorted(path.name for path in out.iterdir()) == ["manifest.json", "test", "train", "val"]
    for part in ("train", "val", "test"):
        assert sorted(path.name for path in (out / part).iterdir()) == ["Crack", "Free"]
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["split"]["seed"] == 4 and manifest["kind"] == "training_set"
    assert [entry["folder"] for entry in manifest["classes"]] == ["Crack", "Free"]


def test_the_manifest_hash_is_checked_without_the_app(stack, tmp_path, dataset):
    pid = import_folders(stack, dataset.build(tmp_path / "src", {"Crack": 6, "Free": 6}))
    out = tmp_path / "out"
    export(stack, pid, out, SplitOptions(seed=2))
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    for part, entry in manifest["parts"].items():
        paths = sorted(p.relative_to(out).as_posix() for p in (out / part).rglob("*") if p.is_file())
        assert entry["files"] == len(paths)
        assert entry["sha256"] == hashlib.sha256("".join(f"{path}\n" for path in paths).encode()).hexdigest()
    per_class = {entry["name"]: sum(entry["images"].values()) for entry in manifest["classes"]}
    assert per_class == {"Crack": 6, "Free": 6}


def test_the_same_seed_and_labels_give_the_same_bytes(stack, tmp_path, dataset):
    pid = import_folders(stack, dataset.build(tmp_path / "src", {"Crack": 7, "Free": 5}))
    export(stack, pid, tmp_path / "one", SplitOptions(seed=9))
    export(stack, pid, tmp_path / "two", SplitOptions(seed=9))
    assert files_of(tmp_path / "one") == files_of(tmp_path / "two")
    export(stack, pid, tmp_path / "three", SplitOptions(seed=10))
    assert files_of(tmp_path / "one").keys() != files_of(tmp_path / "three").keys()


def test_a_part_imports_back_with_its_classes(stack, tmp_path, dataset):
    pid = import_folders(stack, dataset.build(tmp_path / "src", {"Crack": 6, "Free": 4}))
    out = tmp_path / "out"
    export(stack, pid, out, SplitOptions(seed=1))
    back = import_folders(stack, out / "train", name="Back")
    projects, _, labels, _, _ = stack
    names = {entry.id: entry.name for entry in projects.get(back).classes}
    _, page = labels.list_images(back, "all", 0, 100, annotation_type=CLASSIFICATION)
    found = sorted((names[entry.class_id], record.name) for record, entry in page if entry is not None)
    expected = sorted((path.parent.name, path.name) for path in (out / "train").rglob("*.jpg"))
    assert [(name, file.rsplit("/", 1)[-1]) for name, file in found] == expected


def test_the_images_kept_to_measure_go_to_test_with_their_class(stack, tmp_path, dataset):
    pid = import_folders(stack, dataset.build(tmp_path / "src", {"Crack": 8, "Free": 8}), per_class=6)
    _, images, labels, _, _ = stack
    left = plan_training_set(images, labels, pid, CLASSIFICATION, SplitOptions(seed=3))
    assert sum(len(ids) for ids in left.parts.values()) == 12
    kept = plan_training_set(images, labels, pid, CLASSIFICATION, SplitOptions(seed=3, measure=True))
    assert sum(len(ids) for ids in kept.parts.values()) == 16
    held = set(kept.parts[TEST]) - set(left.parts[TEST])
    for item in kept.export.items:
        if item.record.id in held:
            assert item.class_id is not None and part_of(item) == TEST
    assert all(item.image.target.parts[1] != "_unlabeled" for item in kept.export.items)


def test_a_type_without_labels_or_a_format_it_does_not_write_is_refused(stack):
    projects, images, labels, _, _ = stack
    empty = projects.create("Empty").id
    with pytest.raises(NothingToExport):
        plan_training_set(images, labels, empty, CLASSIFICATION, SplitOptions())
    shapes = projects.create("Shapes", types=["segmentation"]).id
    with pytest.raises(TrainingSetFormat):
        plan_training_set(images, labels, shapes, "segmentation", SplitOptions(), "coco")
    with pytest.raises(ExportOutputFormat):
        plan_training_set(images, labels, shapes, "segmentation", SplitOptions(), "", "both")


def test_the_options_follow_the_type():
    assert training_options(CLASSIFICATION, "yolo", "semantic", False).format == ""
    assert training_options("detection", "", "semantic", True).format == "coco"
    assert training_options("detection", "", "semantic", True).include_reference
    masks = training_options("segmentation", "", "instance", False)
    assert (masks.format, masks.output) == ("masks", "instance")
    assert training_options("anomaly", "", "semantic", False).format == ""


def test_a_folder_that_got_files_is_left_alone(stack, tmp_path, dataset):
    pid = import_folders(stack, dataset.build(tmp_path / "src", {"Crack": 3}))
    _, images, labels, _, _ = stack
    plan = plan_training_set(images, labels, pid, CLASSIFICATION, SplitOptions(shares=(100, 0, 0)))
    taken = tmp_path / "taken"
    taken.mkdir()
    (taken / "mine.txt").write_text("keep", encoding="utf-8")
    with pytest.raises(ExportFolderNotEmpty):
        write_training_set(plan, taken, None)
    assert [path.name for path in taken.iterdir()] == ["mine.txt"]


def import_anomaly(stack, root, name="Parts"):
    """Import ``good`` and ``scratch`` folders with masks next to the photos into an anomaly project."""
    projects, images, labels, classes, scheduler = stack
    project = projects.create(name, types=["anomaly"])
    normal = next(entry for entry in project.classes if entry.reserved)
    found = scan_folder(check_folder(str(root)), ROOT, 1)
    choices = [ClassChoice("good", "existing", class_id=normal.id), ClassChoice("scratch", NEW)]
    job = submit_import_labeled(
        scheduler, images, labels, classes, project.id, found.scan, choices, False, True, {},
        annotation_type="anomaly",
    )  # fmt: skip
    assert scheduler.wait(job.id, WAIT).state == "done"
    return project.id


def test_anomaly_is_laid_out_as_mvtec_with_its_masks_in_ground_truth(stack, tmp_path, dataset):
    pid = import_anomaly(stack, dataset.build(tmp_path / "src", {"good": 6, "scratch": 6}, masks=True))
    _, images, labels, _, scheduler = stack
    out = tmp_path / "out"
    job = submit_training_export(scheduler, images, labels, pid, out, "anomaly", SplitOptions(seed=3))
    assert scheduler.wait(job.id, WAIT).state == "done"
    for part in ("train", "val", "test"):
        folders = {path.name for path in (out / part).iterdir()}
        assert folders <= {"good", "scratch", "ground_truth"} and "good" in folders
        for image in (out / part).glob("*/*.jpg"):
            mask = out / part / "ground_truth" / image.parent.name / f"{image.stem}_mask.png"
            assert mask.is_file() and set(np.unique(np.array(Image.open(mask)))) <= {0, 255}
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert [entry["folder"] for entry in manifest["classes"]] == ["good", "", "scratch"]  # Defect has none
    back = import_anomaly(stack, out / "test", name="Back")
    records = list(images.load(back).values())
    assert len(records) == manifest["parts"]["test"]["images"] and all(record.masks for record in records)


def test_several_classes_per_image_go_in_a_labels_csv_per_part_that_reads_back(stack, tmp_path, dataset):
    projects, images, labels, classes, _ = stack
    pid = projects.create("Scenes", multi_label=True).id
    for name in ("Sky", "Tree"):
        classes.add(pid, name)
    root = tmp_path / "scenes"
    dataset.build(root, {"loose": 10})
    images.ingest(pid, scan_folder(check_folder(str(root)), ROOT, 1).scan.candidates)
    ids = sorted(record.id for record, _ in labels.list_images(pid, "all", 0, 20)[1])
    for number, image_id in enumerate(ids):
        labels.set_classes(pid, image_id, [["c001", "c002"], ["c002"], []][number % 3], 0)
    out = tmp_path / "out"
    result = export(stack, pid, out, SplitOptions(seed=5))
    assert result["counts"]["images"] == 10
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["layout"] == "csv"
    assert {entry["name"]: sum(entry["images"].values()) for entry in manifest["classes"]} == {
        "Sky": 4,
        "Tree": 7,
    }
    assert sum(part["none_of_these"] for part in manifest["parts"].values()) == 3
    rows = {}
    for part in ("train", "val", "test"):
        assert sorted(path.name for path in (out / part).iterdir()) == ["images", "labels.csv"]
        with (out / part / "labels.csv").open(encoding="utf-8-sig", newline="") as handle:
            rows.update({row["image_id"]: row["class_name"] for row in csv.DictReader(handle)})
        found = scan_csv(out / part / "labels.csv", None, None)
        assert len(found.scan.candidates) == manifest["parts"][part]["images"]
    assert sorted(rows.values()) == sorted(["Sky;Tree"] * 4 + ["Tree"] * 3 + ["_none"] * 3)
