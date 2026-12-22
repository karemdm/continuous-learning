"""Tests of export.version_set."""

import json

import pytest

from continuous_learning.core.errors_data import NothingToExport, VersionDataMissing
from continuous_learning.core.errors_ml import ModelNotFound
from continuous_learning.core.errors_projects import TypeNotAvailable
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.export.split import TEST, TRAIN, VAL, SplitImage
from continuous_learning.data.importing.classification.labeled_folder import ROOT, scan_folder
from continuous_learning.data.importing.classification.labeled_import import submit_import_labeled
from continuous_learning.data.importing.classification.labeled_names import NEW
from continuous_learning.data.importing.classification.labeled_plan import ClassChoice
from continuous_learning.data.importing.reference_split import TEACH_SOME
from continuous_learning.data.media.image_collect import check_folder
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.versions.models import write_card
from continuous_learning.ml.versions.version_set import (
    CHECK_FROM_NOW,
    CHECK_FROM_VERSION,
    plan_version_set,
    submit_version_export,
    version_parts,
)
from continuous_learning.projects.classes import Classes
from continuous_learning.projects.projects import Projects

WAIT = 120  # seconds; only reached when a test is about to fail (a busy machine is slow)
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


@pytest.fixture
def kept(stack, tmp_path, dataset):
    """A project of 2 classes of 8 images: 5 of each taught, the other 3 kept to measure."""
    projects, images, labels, classes, scheduler = stack
    project = projects.create("Tiles")
    found = scan_folder(check_folder(str(dataset.build(tmp_path / "src", {"Crack": 8, "Free": 8}))), ROOT, 1)
    choices = [ClassChoice(key, NEW) for key in sorted({key for key in found.scan.keys if key})]
    extra = {"purpose": TEACH_SOME, "per_class": 5, "seed": 1}
    job = submit_import_labeled(
        scheduler, images, labels, classes, project.id, found.scan, choices, False, False, {}, **extra
    )
    assert scheduler.wait(job.id, WAIT).state == "done"
    _, page = labels.list_images(project.id, "all", 0, 100, annotation_type=CLASSIFICATION)
    taught = sorted(record.id for record, entry in page if entry is not None and entry.class_id is not None)
    measured = sorted(record.id for record, entry in page if entry is not None and entry.in_evaluation)
    return project.id, taught, measured


def make_version(stack, pid, number, support, check=None):
    projects = stack[0]
    write_card(projects.path_of(pid), number, {"type": CLASSIFICATION}, support, check)


def read_manifest(out):
    return json.loads((out / "manifest.json").read_text(encoding="utf-8"))


def split_image(name):
    """An image of class c1; a name starting with m is kept to measure."""
    return SplitImage(name, ("c1",), "b", measure=name.startswith("m"))


def test_a_version_puts_what_it_learned_from_in_train_and_its_checks_in_test():
    found = [split_image(name) for name in ("t1", "t2", "m1", "m2")]
    split, source = version_parts(found, ["t1", "t2", "gone"], ["m2", "t1"])
    assert split.parts == {TRAIN: ("t2",), VAL: (), TEST: ("m2", "t1")}
    assert source == {"teaching": 1, "check": 2, "check_from": CHECK_FROM_VERSION, "missing": 1}


def test_a_version_without_its_checks_takes_the_images_kept_to_measure_now():
    found = [split_image(name) for name in ("t1", "m1", "m2")]
    split, source = version_parts(found, ["t1"], None)
    assert split.parts[TEST] == ("m1", "m2") and split.parts[TRAIN] == ("t1",)
    assert source["check_from"] == CHECK_FROM_NOW and source["missing"] == 0


def test_the_data_of_a_version_is_written_with_a_manifest_that_names_it(stack, tmp_path, kept):
    pid, taught, measured = kept
    make_version(stack, pid, 1, taught[:6], measured[:4])
    _, images, labels, _, scheduler = stack
    out = tmp_path / "out"
    job = submit_version_export(scheduler, images, labels, pid, out, CLASSIFICATION, 1)
    done = scheduler.wait(job.id, WAIT)
    assert done.state == "done", (done.error_code, done.error_params)
    assert job.params["version"] == 1 and "seed" not in job.params
    assert [done.result["counts"][part] for part in (TRAIN, VAL, TEST)] == [6, 0, 4]
    manifest = read_manifest(out)
    assert manifest["split"] == {
        "version": 1,
        "teaching": 6,
        "check": 4,
        "check_from": CHECK_FROM_VERSION,
        "missing": 0,
    }
    assert sum(entry["images"][TEST] for entry in manifest["classes"]) == 4
    assert not (out / VAL).exists()


def test_the_same_version_gives_the_same_plan(stack, kept):
    pid, taught, measured = kept
    make_version(stack, pid, 1, taught, None)
    _, images, labels, _, _ = stack
    one = plan_version_set(images, labels, pid, CLASSIFICATION, 1)
    two = plan_version_set(images, labels, pid, CLASSIFICATION, 1)
    assert one.parts == two.parts and one.parts[TEST] == tuple(measured)
    assert one.source["check_from"] == CHECK_FROM_NOW


def test_a_version_that_is_missing_or_kept_no_ids_is_refused(stack, kept):
    pid, taught, _ = kept
    _, images, labels, _, _ = stack
    with pytest.raises(ModelNotFound):
        plan_version_set(images, labels, pid, CLASSIFICATION, 3)
    make_version(stack, pid, 1, None)
    with pytest.raises(VersionDataMissing):
        plan_version_set(images, labels, pid, CLASSIFICATION, 1)
    make_version(stack, pid, 2, ["z" * 16], [])
    with pytest.raises(NothingToExport):
        plan_version_set(images, labels, pid, CLASSIFICATION, 2)


def test_a_type_without_a_training_set_is_refused(stack, kept, monkeypatch):
    pid, taught, _ = kept
    _, images, labels, _, _ = stack
    monkeypatch.setattr("continuous_learning.ml.versions.version_set.TRAINING_TYPES", ())
    with pytest.raises(TypeNotAvailable):
        plan_version_set(images, labels, pid, CLASSIFICATION, 1)
