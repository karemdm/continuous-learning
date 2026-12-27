"""Tests of detection.measure."""

import json
import sys
from functools import partial
from pathlib import Path

import pytest
from tests.conftest import answer_of

from continuous_learning.core.errors_ml import (
    ModelNotPredictable,
)
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.groups import save_groups
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.boxes.boxes import BoxInput
from continuous_learning.labeling.classes.constants import HUMAN
from continuous_learning.labeling.classes.summaries import ObjectImport
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.catalog.families import Families
from continuous_learning.ml.core import operation
from continuous_learning.ml.core.finetune_data import open_entries
from continuous_learning.ml.core.runner import Limits
from continuous_learning.ml.detection import detect
from continuous_learning.ml.detection import measure as detect_measure
from continuous_learning.ml.envs.devices import DeviceProbe
from continuous_learning.ml.versions.models import list_cards, read_support, version_dir, write_card
from continuous_learning.ml.versions.versions import read_answers
from continuous_learning.projects.classes import Classes
from continuous_learning.projects.evaluate_options import write_leave_out_difficult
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


asked: list[list[str]] = []  # the images each Measure again asked the worker for (``spy_on_predicted``)


def spy_on_predicted(job_id, family, variant, device, operation, params, component, inputs):
    asked.append([str(item["id"]) for item in inputs["predict"]])
    return REAL_WORKER_SPEC(job_id, family, variant, device, operation, params, component, inputs)


def test_two_measurements_asked_at_once_queue_one_job_that_both_follow(kit, at_once):
    kit.populate(teach=6, references=4, unlabelled=0)
    kit.scheduler.wait(kit.train().id, WAIT)
    ask = partial(
        detect_measure.submit_measure,
        kit.scheduler,
        kit.images,
        kit.labels,
        kit.families,
        kit.devices,
        kit.pid,
        "detection",
        1,
        "cpu",
        FAST,
    )
    with kit.scheduler.hold():
        jobs = at_once(kit.scheduler, ask)
    assert len(jobs) == 2 and jobs[0].id == jobs[1].id
    assert [job.kind for job in kit.scheduler.list(kit.pid)].count("ml_measure") == 1
    kit.scheduler.wait(jobs[0].id, WAIT)


def test_measuring_again_predicts_on_the_reference_it_has_now_and_keeps_the_card_as_it_was(kit, monkeypatch):
    found = kit.populate(teach=6, references=12, unlabelled=2)
    kit.scheduler.wait(kit.train().id, WAIT)
    before = list_cards(kit.project_dir)[0]["measure"]
    for image_id in found["references"][:3]:  # labelled since: they leave the reference
        kit.labels.set_boxes(kit.pid, image_id, kit.boxes(0), 0)
    asked.clear()
    monkeypatch.setattr(operation, "worker_spec", spy_on_predicted)
    job = detect_measure.submit_measure(
        kit.scheduler, kit.images, kit.labels, kit.families, kit.devices, kit.pid, "detection", 1, "cpu", FAST
    )
    assert (job.kind, job.params["model"]) == ("ml_measure", 1)
    done = kit.scheduler.wait(job.id, WAIT)
    assert done.state == "done", (done.error_code, done.error_params)
    after = list_cards(kit.project_dir)[0]
    assert before["n"]["images"] == 12 and after["measure"]["n"]["images"] == 9
    assert after["measured_again"] and "measured_again" not in before
    on_disk = json.loads((version_dir(kit.project_dir, 1) / "card.json").read_text(encoding="utf-8"))
    assert on_disk["measure"]["n"]["images"] == 12  # the card of the day it was made stays
    assert set(read_answers(kit.project_dir, 1)) >= set(found["references"]) | set(found["unlabelled"])
    assert [sorted(ids) for ids in asked] == [sorted(found["references"][3:])]  # fewer than the cap: all
    assert after["measure"]["subset"] == {"total": 9, "used": 9, "cap": 300}


def test_measuring_again_a_large_reference_predicts_only_the_images_it_measures(kit, monkeypatch):
    monkeypatch.setattr(detect_measure, "SUBSET_CAP", 5)
    found = kit.populate(teach=6, references=12, unlabelled=0)
    learned = kit.scheduler.wait(kit.train().id, WAIT)  # it predicts the 12 and measures 5 of them
    assert learned.state == "done", (learned.error_code, learned.error_params)
    before = list_cards(kit.project_dir)[0]["measure"]
    entries = open_entries(kit.labels, kit.pid, "detection")
    examples = read_support(kit.project_dir, 1) or []
    chosen = detect_measure.choose_reference(kit.labels, kit.pid, "detection", entries, examples, {})
    backwards = dict(reversed(list(entries.items())))
    assert set(
        detect_measure.choose_reference(kit.labels, kit.pid, "detection", backwards, examples, {}).ids
    ) == set(chosen.ids)
    asked.clear()
    monkeypatch.setattr(operation, "worker_spec", spy_on_predicted)
    job = detect_measure.submit_measure(
        kit.scheduler, kit.images, kit.labels, kit.families, kit.devices, kit.pid, "detection", 1, "cpu", FAST
    )
    done = kit.scheduler.wait(job.id, WAIT)
    assert done.state == "done", (done.error_code, done.error_params)
    assert asked == [chosen.ids] and len(chosen.ids) == 5 and set(chosen.ids) <= set(found["references"])
    assert done.result["measure"] == before  # the same images, the same numbers, the same record
    assert before["subset"] == {"total": 12, "used": 5, "cap": 5} and before["without_answer"] == 0
    shown, _ = detect_measure.reference_boxes(
        kit.labels, kit.pid, "detection", read_answers(kit.project_dir, 1) or {}, {}, examples
    )
    assert [image.image_id for image in shown] == chosen.ids  # the errors view shows the images measured


def test_a_reference_image_nearly_the_same_as_an_example_is_never_measured_nor_shown(kit, monkeypatch):
    found = kit.populate(teach=6, references=12, unlabelled=0)
    near, alike = found["references"][:2], found["references"][2:4]
    groups = {found["taught"][0]: "g1", near[0]: "g1", near[1]: "g1", alike[0]: "g2", alike[1]: "g2"}
    save_groups(kit.project_dir, "fp", 0.95, groups)
    learned = kit.scheduler.wait(kit.train().id, WAIT)
    assert learned.state == "done", (learned.error_code, learned.error_params)
    measure = list_cards(kit.project_dir)[0]["measure"]
    assert measure["n"]["images"] == 10 and measure["similar_to_example"] == 2
    assert measure["subset"]["total"] == 10 and measure["groups"] == 9  # the two alike are one group
    asked.clear()
    monkeypatch.setattr(operation, "worker_spec", spy_on_predicted)
    job = detect_measure.submit_measure(
        kit.scheduler, kit.images, kit.labels, kit.families, kit.devices, kit.pid, "detection", 1, "cpu", FAST
    )
    done = kit.scheduler.wait(job.id, WAIT)
    assert done.state == "done", (done.error_code, done.error_params)
    assert sorted(asked[0]) == sorted(found["references"][2:])  # the near-copies are not even predicted
    assert done.result["measure"]["similar_to_example"] == 2 and done.result["measure"]["n"]["images"] == 10
    shown, _ = detect_measure.reference_boxes(
        kit.labels, kit.pid, "detection", read_answers(kit.project_dir, 1) or {}, groups, found["taught"]
    )
    assert {image.image_id for image in shown} == set(found["references"][2:])


handed: list[object] = []  # the components given to the worker by ``spy_on_worker_spec``

REAL_WORKER_SPEC = operation.worker_spec


def spy_on_worker_spec(job_id, family, variant, device, operation, params, component, inputs):
    handed.append(component)
    return REAL_WORKER_SPEC(job_id, family, variant, device, operation, params, component, inputs)


def test_measuring_again_hands_the_networks_of_the_version_to_the_worker(kit, monkeypatch):
    kit.populate(teach=6, references=12, unlabelled=0)
    kit.scheduler.wait(kit.train().id, WAIT)
    handed.clear()
    monkeypatch.setattr(detect_measure, "component_specs", lambda *_: {"model": {"id": "net"}})
    monkeypatch.setattr(operation, "worker_spec", spy_on_worker_spec)
    job = detect_measure.submit_measure(
        kit.scheduler, kit.images, kit.labels, kit.families, kit.devices, kit.pid, "detection", 1, "cpu", FAST
    )
    done = kit.scheduler.wait(job.id, WAIT)
    assert done.state == "done", (done.error_code, done.error_params)
    assert handed == [{"model": {"id": "net"}}]


def test_a_cancelled_measure_again_changes_nothing(kit):
    kit.populate(teach=6, references=12, unlabelled=0)
    kit.scheduler.wait(kit.train().id, WAIT)
    job = detect_measure.submit_measure(
        kit.scheduler, kit.images, kit.labels, kit.families, kit.devices, kit.pid, "detection", 1, "cpu", FAST
    )
    kit.scheduler.cancel(job.id)
    kit.scheduler.wait(job.id, WAIT)
    assert "measured_again" not in list_cards(kit.project_dir)[0]


def test_a_version_without_artefact_does_not_measure_again(kit):
    kit.populate(teach=2, references=0, unlabelled=0)
    (version_dir(kit.project_dir, 1)).mkdir(parents=True)
    card = {"type": "detection", "family": "fake-detect", "variant": "mean", "params": {}, "artefact": {}}
    write_card(kit.project_dir, 1, card)
    with pytest.raises(ModelNotPredictable):
        detect_measure.submit_measure(
            kit.scheduler, kit.images, kit.labels, kit.families, kit.devices, kit.pid, "detection", 1
        )


def test_measuring_again_leaves_difficult_reference_boxes_out_only_when_the_project_says_so(kit):
    kit.populate(teach=6, references=0, unlabelled=0)
    hard = BoxInput(None, kit.class_ids[0], SHAPES[0], HUMAN, None, frozenset({"difficult"}))
    for number, image_id in enumerate(kit.add_images(12)):
        first = [hard] if number < 3 else kit.boxes(0)
        answer_of(
            kit.labels.import_box_reference_batch(
                kit.pid, [ObjectImport(image_id, (*first, *kit.boxes(1)), True)], "measure_all"
            )
        )
    kit.scheduler.wait(kit.train().id, WAIT)

    def measure_again():
        job = detect_measure.submit_measure(
            kit.scheduler,
            kit.images,
            kit.labels,
            kit.families,
            kit.devices,
            kit.pid,
            "detection",
            1,
            "cpu",
            FAST,
        )
        assert kit.scheduler.wait(job.id, WAIT).state == "done"
        return list_cards(kit.project_dir)[0]["measure"]

    off = measure_again()
    assert off["left_out"] == 0 and off["leave_out_difficult"] is False
    write_leave_out_difficult(kit.project_dir, "detection", True)
    on = measure_again()
    assert on["left_out"] == 3 and on["leave_out_difficult"] is True
    assert on["n"]["instances"] == off["n"]["instances"] - 3
