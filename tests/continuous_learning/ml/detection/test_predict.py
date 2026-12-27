"""Tests of detection.predict."""

import json
import sys
from functools import partial
from pathlib import Path

import pytest
from tests.conftest import answer_of

from continuous_learning.core.errors_ml import (
    ModelNotCurrent,
    ModelNotPredictable,
)
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.boxes.boxes import BoxInput
from continuous_learning.labeling.classes.constants import HUMAN
from continuous_learning.labeling.classes.summaries import ObjectImport
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.catalog.families import Families, resolve_params
from continuous_learning.ml.core.runner import Limits
from continuous_learning.ml.detection import detect, predict
from continuous_learning.ml.envs.devices import DeviceProbe
from continuous_learning.ml.versions.models import version_dir, write_card
from continuous_learning.ml.versions.promote import make_current
from continuous_learning.ml.versions.versions import write_current
from continuous_learning.projects.classes import Classes
from continuous_learning.projects.image_records import Candidate
from continuous_learning.projects.projects import Projects

WAIT = 60

FAST = Limits(heartbeat=20.0, cancel_grace=5.0, exit_grace=5.0, poll=0.02)

SHAPES = {0: (0.1, 0.1, 0.3, 0.3), 1: (0.55, 0.5, 0.35, 0.4)}


class DetectKit:
    """A project of boxes, the scheduler and the in-tree catalogue (``fake-detect`` runs for real)."""

    def __init__(self, workspace, folder: Path, make_image) -> None:
        self.projects = Projects(workspace)
        self.images = Images(self.projects)
        self.labels = Labels(self.projects, self.images)
        self.classes = Classes(self.projects, self.labels.count_class)
        self.scheduler = Scheduler(workspace)
        self.scheduler.start()
        self.devices = DeviceProbe(Path(sys.executable), ["numpy"])
        self.families = Families()
        self.folder = folder
        self.make_image = make_image
        self.pid = self.projects.create("Parts", types=["classification", "detection"]).id
        self.class_ids = [
            self.classes.add(self.pid, name, annotation_type="detection").id for name in ("Scratch", "Dent")
        ]
        self.seed = 0

    @property
    def project_dir(self) -> Path:
        return self.projects.path_of(self.pid)

    def add_images(self, count: int) -> list[str]:
        paths = []
        for _ in range(count):
            self.seed += 1
            paths.append(self.make_image(self.folder / f"{self.seed}.jpg", seed=self.seed, size=(80, 60)))
        self.images.ingest(
            self.pid, [Candidate(path, path.name, "src") for path in paths], lambda *_: None, lambda: False
        )
        by_name = {record.name: image_id for image_id, record in self.images.load(self.pid).items()}
        return [by_name[path.name] for path in paths]

    def boxes(self, *kinds: int) -> list[BoxInput]:
        return [BoxInput(None, self.class_ids[kind], SHAPES[kind], HUMAN) for kind in kinds]

    def populate(self, teach: int, references: int, unlabelled: int) -> dict[str, list[str]]:
        """``teach`` images with a box of each class (complete), ``references`` with reference boxes of both
        classes and ``unlabelled`` with nothing."""
        taught = self.add_images(teach)
        for image_id in taught:
            self.labels.set_boxes(self.pid, image_id, self.boxes(0, 1), 0, complete=True)
        kept = self.add_images(references)
        for image_id in kept:
            answer_of(
                self.labels.import_box_reference_batch(
                    self.pid, [ObjectImport(image_id, tuple(self.boxes(0, 1)), True)], "measure_all"
                )
            )
        return {"taught": taught, "references": kept, "unlabelled": self.add_images(unlabelled)}

    def train(self, **options):
        return detect.submit_train(
            self.scheduler,
            self.images,
            self.labels,
            self.families,
            self.devices,
            self.pid,
            family_id=options.pop("family_id", "fake-detect"),
            device="cpu",
            limits=FAST,
            **options,
        )


@pytest.fixture
def kit(tmp_path, make_image):
    with Workspace.open(tmp_path / "ws") as workspace:
        made = DetectKit(workspace, tmp_path / "src", make_image)
        yield made
        made.scheduler.shutdown()


def test_making_the_version_current_writes_box_suggestions_and_predict_refreshes_them(kit):
    found = kit.populate(teach=6, references=2, unlabelled=2)
    kit.scheduler.wait(kit.train().id, WAIT)
    with pytest.raises(ModelNotCurrent):
        predict.submit_predict(kit.scheduler, kit.images, kit.labels, kit.families, kit.devices, kit.pid)
    applied = make_current(kit.scheduler, kit.images, kit.labels, kit.pid, "detection", 1)
    assert kit.scheduler.wait(applied.id, WAIT).result["suggested"] == 0  # the live loop wrote them already
    kit.scheduler.wait(kit.train().id, WAIT)  # a version made after the current one writes nothing
    assert {
        item["model"]
        for item in kit.labels.get(kit.pid, found["unlabelled"][0], annotation_type="detection").suggestions
    } == {1}
    target = found["unlabelled"][0]
    suggestions = kit.labels.get(kit.pid, target, annotation_type="detection").suggestions
    assert suggestions and {item["kind"] for item in suggestions} == {"box"}
    assert {item["model"] for item in suggestions} == {1}
    kit.labels.set_boxes(kit.pid, found["unlabelled"][1], kit.boxes(0), 0)  # labelled since: left alone
    job = predict.submit_predict(
        kit.scheduler, kit.images, kit.labels, kit.families, kit.devices, kit.pid, device="cpu", limits=FAST
    )
    done = kit.scheduler.wait(job.id, WAIT)
    assert done.state == "done", (done.error_code, done.error_params)
    assert done.result["predicted"] == 3 and done.result["current"] is True
    after = kit.labels.get(kit.pid, target, annotation_type="detection").suggestions
    assert {item["run"] for item in after} == {job.id}


def test_two_predictions_asked_at_once_queue_one_job_that_both_follow(kit, at_once):
    kit.populate(teach=6, references=2, unlabelled=2)
    kit.scheduler.wait(kit.train().id, WAIT)
    write_current(kit.project_dir, "detection", 1)
    ask = partial(
        predict.submit_predict, kit.scheduler, kit.images, kit.labels, kit.families, kit.devices, kit.pid
    )
    with kit.scheduler.hold():
        jobs = at_once(kit.scheduler, ask)
    assert len(jobs) == 2 and jobs[0].id == jobs[1].id
    assert [job.kind for job in kit.scheduler.list(kit.pid)].count(predict.PREDICT) == 1
    kit.scheduler.wait(jobs[0].id, WAIT)


def test_a_prediction_after_another_version_became_current_writes_nothing(kit, monkeypatch):
    kit.populate(teach=6, references=0, unlabelled=2)
    kit.scheduler.wait(kit.train().id, WAIT)
    write_current(kit.project_dir, "detection", 1)
    monkeypatch.setattr(predict, "writes_suggestions", lambda *_: False)
    job = predict.submit_predict(kit.scheduler, kit.images, kit.labels, kit.families, kit.devices, kit.pid)
    done = kit.scheduler.wait(job.id, WAIT)
    assert done.result["suggested"] == 0 and done.result["current"] is False


def test_a_version_without_artefact_or_of_another_family_does_not_predict(kit):
    kit.populate(teach=2, references=0, unlabelled=0)
    (version_dir(kit.project_dir, 1)).mkdir(parents=True)
    card = {"type": "detection", "family": "fake-detect", "variant": "mean", "params": {}, "artefact": {}}
    write_card(kit.project_dir, 1, card)
    write_current(kit.project_dir, "detection", 1)
    with pytest.raises(ModelNotPredictable):
        predict.submit_predict(kit.scheduler, kit.images, kit.labels, kit.families, kit.devices, kit.pid)


def add_region_version(kit, names=("Scratch", "Dent"), number=1):
    """A version of ``fake-semantic`` in the segmentation type, written by hand, current."""
    if "segmentation" not in kit.projects.get(kit.pid).types:
        kit.projects.add_type(kit.pid, "segmentation")
    ids = [kit.classes.add(kit.pid, name, annotation_type="segmentation").id for name in names]
    weights = version_dir(kit.project_dir, number) / "weights" / "fake.json"
    weights.parent.mkdir(parents=True)
    model = {name: {"bbox": list(SHAPES[index]), "n": 1} for index, name in enumerate(ids)}
    weights.write_text(json.dumps({"classes": model}), encoding="utf-8")
    family = Families().get("fake-semantic")
    card = {
        "type": "segmentation",
        "family": "fake-semantic",
        "family_version": 1,
        "approach": "finetune",
        "variant": "mean",
        "params": resolve_params(family, {}, "cpu"),
        "classes": ids,
        "artefact": {"kind": "weights", "files": ["weights/fake.json"]},
        "licences": ["MIT"],
        "research_only": False,
    }
    write_card(kit.project_dir, number, card)
    write_current(kit.project_dir, "segmentation", number)
    return ids


def test_the_current_derived_version_predicts_again_on_its_recorded_source(kit):
    found = kit.populate(teach=12, references=12, unlabelled=3)
    add_region_version(kit)
    done = kit.scheduler.wait(kit.train(family_id="det-derived-regions").id, WAIT)
    number = done.result["model"]
    write_current(kit.project_dir, "detection", number)
    job = predict.submit_predict(kit.scheduler, kit.images, kit.labels, kit.families, kit.devices, kit.pid)
    again = kit.scheduler.wait(job.id, WAIT)
    assert again.state == "done", (again.error_code, again.error_params)
    assert again.result["predicted"] == len(found["unlabelled"]) + len(found["references"])
