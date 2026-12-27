"""Tests of segment."""

import sys
import tracemalloc
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from tests.conftest import answer_of

from continuous_learning.core.errors_ml import (
    FamilyNotTrainable,
    ModelNotCurrent,
    ModelNotPredictable,
    NotEnoughExamples,
    WorkerProtocol,
)
from continuous_learning.core.errors_projects import TypeNotAvailable
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.classes.summaries import ObjectImport
from continuous_learning.labeling.labels import Labels
from continuous_learning.labeling.shapes.shapes import MASK, POLYGON, ShapeInput
from continuous_learning.ml.catalog.families import Families
from continuous_learning.ml.core import finetune_choice, operation
from continuous_learning.ml.core.runner import Limits
from continuous_learning.ml.embeddings.ranking import UNSURE
from continuous_learning.ml.envs.devices import DeviceProbe
from continuous_learning.ml.segmentation import predict as segment_predict
from continuous_learning.ml.segmentation import segment
from continuous_learning.ml.segmentation import state as segment_state
from continuous_learning.ml.segmentation.mask_predictions import REGIONS_FOLDER
from continuous_learning.ml.versions.models import list_cards
from continuous_learning.ml.versions.promote import make_current
from continuous_learning.ml.versions.versions import (
    list_runs,
    read_answers,
    read_current,
    read_order,
    write_current,
)
from continuous_learning.projects.classes import Classes
from continuous_learning.projects.image_records import Candidate
from continuous_learning.projects.projects import Projects
from continuous_learning.web.api.system.jobs_api import job_out

WAIT = 60

FAST = Limits(heartbeat=20.0, cancel_grace=5.0, exit_grace=5.0, poll=0.02)

TRIANGLE = [[0.5, 0.5], [0.9, 0.5], [0.7, 0.9]]

SEGMENTATION = "segmentation"


class SegmentKit:
    """A project of polygons and masks, the scheduler and the in-tree catalogue (the fakes run for real)."""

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
        self.pid = self.projects.create("Parts", types=["classification", SEGMENTATION]).id
        self.class_ids = [
            self.classes.add(self.pid, name, annotation_type=SEGMENTATION).id for name in ("Scratch", "Dent")
        ]
        self.seed = 0

    @property
    def project_dir(self) -> Path:
        return self.projects.path_of(self.pid)

    def add_images(self, count: int, size: tuple[int, int] = (80, 60)) -> list[str]:
        paths = []
        for _ in range(count):
            self.seed += 1
            paths.append(self.make_image(self.folder / f"{self.seed}.jpg", seed=self.seed, size=size))
        self.images.ingest(
            self.pid, [Candidate(path, path.name, "src") for path in paths], lambda *_: None, lambda: False
        )
        by_name = {record.name: image_id for image_id, record in self.images.load(self.pid).items()}
        return [by_name[path.name] for path in paths]

    def shapes(self) -> list[ShapeInput]:
        pixels = np.zeros((60, 80), dtype=bool)
        pixels[6:24, 8:32] = True
        return [
            ShapeInput(None, self.class_ids[0], MASK, mask=pixels),
            ShapeInput(None, self.class_ids[1], POLYGON, points=tuple(map(tuple, TRIANGLE))),
        ]

    def add_reference(self, count: int) -> list[str]:
        ids = self.add_images(count)
        for image_id in ids:
            answer_of(
                self.labels.import_shape_reference_batch(
                    self.pid,
                    [ObjectImport(image_id, tuple(self.shapes()), True)],
                    "measure_all",
                    annotation_type=SEGMENTATION,
                )
            )
        return ids

    def populate(self, teach: int, unlabelled: int) -> dict[str, list[str]]:
        taught = self.add_images(teach)
        for image_id in taught:
            self.labels.set_shapes(
                self.pid, image_id, self.shapes(), 0, annotation_type=SEGMENTATION, complete=True
            )
        return {"taught": taught, "unlabelled": self.add_images(unlabelled)}

    def train(self, **options):
        return segment.submit_train(
            self.scheduler,
            self.images,
            self.labels,
            self.families,
            self.devices,
            self.pid,
            family_id=options.pop("family_id", "fake-instance"),
            device="cpu",
            limits=FAST,
            **options,
        )

    def predict(self, **options):
        return segment_predict.submit_predict(
            self.scheduler,
            self.images,
            self.labels,
            self.families,
            self.devices,
            self.pid,
            device="cpu",
            limits=FAST,
            **options,
        )


@pytest.fixture
def kit(tmp_path, make_image):
    with Workspace.open(tmp_path / "ws") as workspace:
        made = SegmentKit(workspace, tmp_path / "src", make_image)
        yield made
        made.scheduler.shutdown()


def test_two_trainings_asked_at_once_queue_one_job_and_other_settings_queue_another(kit, at_once):
    kit.populate(teach=12, unlabelled=0)
    with kit.scheduler.hold():
        jobs = at_once(kit.scheduler, kit.train)
        other = kit.train(params={"score_by_fit": True})
    assert len(jobs) == 2 and jobs[0].id == jobs[1].id and other.id != jobs[0].id
    assert job_out(other).params["settings"]  # the jobs list can show it
    assert [job.kind for job in kit.scheduler.list(kit.pid)].count("ml_train") == 2
    kit.scheduler.wait(other.id, WAIT)


def test_a_training_of_separate_objects_makes_a_version_with_answers_and_mask_suggestions(kit):
    found = kit.populate(teach=12, unlabelled=3)
    job = kit.train(params={"score_by_fit": True})
    assert (job.kind, job.lane, job.params["family"]) == ("ml_train", "cpu", "fake-instance")
    done = kit.scheduler.wait(job.id, WAIT)
    assert done.state == "done", (done.error_code, done.error_params)
    assert done.result["model"] == 1 and done.result["output"] == "instance_masks"
    assert done.result["counts"] == {"classes": 2, "support_images": 12, "instances": 24}
    card = list_cards(kit.project_dir)[0]
    assert (card["type"], card["family"], card["output"], card["provides_scores"]) == (
        SEGMENTATION,
        "fake-instance",
        "instance_masks",
        False,
    )
    assert card["classes"] == kit.class_ids and card["split"]["train"] + card["split"]["validation"] == 12
    # a version learned from labels records the licence of its family, as boxes do
    assert card["licences"] == ["Apache-2.0"] and card["research_only"] is False and "source" not in card
    assert card["levels"]["rule"] and card["suggested"]["masks"] == sum(
        card["suggested"][level] for level in ("likely", "uncertain")
    )
    answers = read_answers(kit.project_dir, 1)
    assert set(answers) == set(found["unlabelled"])
    first = answers[found["unlabelled"][0]]["masks"][0]
    assert set(first) == {"class", "score", "level", "bbox", "area"}
    record = kit.labels.get(kit.pid, found["unlabelled"][0], annotation_type=SEGMENTATION)
    assert record.suggestions and {item["kind"] for item in record.suggestions} == {"mask"}
    assert len(record.suggestions) == len(answers[found["unlabelled"][0]]["masks"])
    assert all(item["png"].startswith(f"masks/{found['unlabelled'][0]}/s") for item in record.suggestions)
    assert (kit.project_dir / record.suggestions[0]["png"]).is_file()
    assert kit.labels.get(kit.pid, found["taught"][0], annotation_type=SEGMENTATION).suggestions == ()
    assert list_runs(kit.project_dir)[0]["state"] == "done"


def test_a_training_of_regions_writes_region_suggestions_with_levels_from_real_scores(kit):
    found = kit.populate(teach=12, unlabelled=2)
    done = kit.scheduler.wait(kit.train(family_id="fake-semantic").id, WAIT)
    assert done.state == "done", (done.error_code, done.error_params)
    card = list_cards(kit.project_dir)[0]
    assert (card["output"], card["provides_scores"]) == ("region_probs", True)
    record = kit.labels.get(kit.pid, found["unlabelled"][0], annotation_type=SEGMENTATION)
    assert record.suggestions and {item["kind"] for item in record.suggestions} == {"region"}
    classes = [item["class"] for item in record.suggestions]
    assert len(classes) == len(set(classes))  # one region per class
    assert {item["level"] for item in record.suggestions} <= {"likely", "uncertain"}


def test_the_levels_are_calibrated_on_the_validation_images(kit):
    kit.populate(teach=24, unlabelled=1)
    done = kit.scheduler.wait(kit.train(params={"score_by_fit": True, "validation_share": 0.5}).id, WAIT)
    assert done.state == "done", (done.error_code, done.error_params)
    levels = list_cards(kit.project_dir)[0]["levels"]
    assert levels["likely"]["status"] in {"calibrated", "too_few_examples", "unreachable"}
    assert levels["likely"]["answers"] >= 0


def test_predict_refreshes_the_suggestions_of_the_current_version(kit):
    found = kit.populate(teach=6, unlabelled=2)
    kit.scheduler.wait(kit.train().id, WAIT)
    with pytest.raises(ModelNotCurrent):
        kit.predict()
    write_current(kit.project_dir, SEGMENTATION, 1)
    target = found["unlabelled"][0]
    kit.labels.set_shapes(kit.pid, found["unlabelled"][1], kit.shapes(), 0, annotation_type=SEGMENTATION)
    job = kit.predict()
    done = kit.scheduler.wait(job.id, WAIT)
    assert done.state == "done", (done.error_code, done.error_params)
    assert done.result["predicted"] == 1 and done.result["current"] is True and done.result["suggested"] == 1
    after = kit.labels.get(kit.pid, target, annotation_type=SEGMENTATION).suggestions
    assert after and {item["run"] for item in after} == {job.id}


def test_trainings_are_refused_before_queueing_when_they_cannot_run(kit):
    with pytest.raises(NotEnoughExamples):
        kit.train()
    kit.populate(teach=2, unlabelled=0)
    with pytest.raises(FamilyNotTrainable):
        kit.train(family_id="fake-detect")
    with pytest.raises(TypeNotAvailable):
        kit.train(annotation_type="classification")
    with pytest.raises(TypeNotAvailable):
        kit.predict(annotation_type="classification")
    assert kit.scheduler.list() == []


def test_a_version_of_another_family_cannot_be_predicted_with_this_module(kit):
    kit.populate(teach=4, unlabelled=1)
    kit.scheduler.wait(kit.train().id, WAIT)
    write_current(kit.project_dir, SEGMENTATION, 1)
    card_path = kit.project_dir / "models" / "m1" / "card.json"
    text = card_path.read_text(encoding="utf-8").replace('"fake-instance"', '"fake-detect"')
    card_path.write_text(text, encoding="utf-8")
    with pytest.raises(ModelNotPredictable):
        kit.predict()


def test_a_cancel_makes_no_version(kit):
    kit.populate(teach=4, unlabelled=20)
    job = kit.train(params={"delay_ms": 200})
    kit.scheduler.cancel(job.id)
    done = kit.scheduler.wait(job.id, WAIT)
    assert done.state == "cancelled" and list_cards(kit.project_dir) == []


def test_a_file_the_core_refuses_stops_the_job(kit, monkeypatch):
    kit.populate(teach=4, unlabelled=2)

    def refuse(*_):
        raise WorkerProtocol("instances/x.npz: unexpected file")

    monkeypatch.setattr(segment_state, "check_files", refuse)
    done = kit.scheduler.wait(kit.train().id, WAIT)
    assert done.state == "failed" and done.error_code == "worker_protocol"
    assert list_cards(kit.project_dir) == [] and list_runs(kit.project_dir)[0]["state"] == "failed"


def test_making_a_version_current_queues_its_prediction_that_writes_the_suggestions(kit):
    found = kit.populate(teach=6, unlabelled=2)
    kit.scheduler.wait(kit.train().id, WAIT)
    kit.scheduler.wait(kit.train(family_id="fake-semantic").id, WAIT)
    job = make_current(
        kit.scheduler, kit.images, kit.labels, kit.pid, SEGMENTATION, 1, kit.families, kit.devices
    )
    assert job is not None and job.kind == "ml_predict" and job.params["model"] == 1
    done = kit.scheduler.wait(job.id, WAIT)
    assert done.state == "done", (done.error_code, done.error_params)
    assert done.result["current"] is True and done.result["suggested"] == 2
    assert read_current(kit.project_dir, SEGMENTATION) == 1
    first = kit.labels.get(kit.pid, found["unlabelled"][0], annotation_type=SEGMENTATION).suggestions
    assert first and {item["kind"] for item in first} == {"mask"}
    second = make_current(
        kit.scheduler, kit.images, kit.labels, kit.pid, SEGMENTATION, 2, kit.families, kit.devices
    )
    assert second is not None and kit.scheduler.wait(second.id, WAIT).state == "done"
    after = kit.labels.get(kit.pid, found["unlabelled"][0], annotation_type=SEGMENTATION).suggestions
    assert {item["kind"] for item in after} == {"region"}  # the new current version replaced the old ones


def test_a_version_that_cannot_predict_still_becomes_current_without_a_job(kit):
    kit.populate(teach=4, unlabelled=1)
    kit.scheduler.wait(kit.train().id, WAIT)
    assert make_current(kit.scheduler, kit.images, kit.labels, kit.pid, SEGMENTATION, 1) is None
    assert read_current(kit.project_dir, SEGMENTATION) == 1
    card_path = kit.project_dir / "models" / "m1" / "card.json"
    text = card_path.read_text(encoding="utf-8").replace('"fake-instance"', '"fake-detect"')
    card_path.write_text(text, encoding="utf-8")
    refused = make_current(
        kit.scheduler, kit.images, kit.labels, kit.pid, SEGMENTATION, 1, kit.families, kit.devices
    )
    assert refused is None and read_current(kit.project_dir, SEGMENTATION) == 1


def test_a_version_of_regions_keeps_the_measure_of_the_position_prior_on_its_card(kit):
    kit.populate(teach=8, unlabelled=1)
    kit.add_reference(3)
    done = kit.scheduler.wait(kit.train(family_id="fake-semantic").id, WAIT)
    assert done.state == "done", (done.error_code, done.error_params)
    baseline = list_cards(kit.project_dir)[0]["baseline"]
    assert baseline["name"] == "position_prior" and {"status", "n"} <= set(baseline)


def test_a_version_of_objects_has_no_baseline(kit):
    kit.populate(teach=6, unlabelled=1)
    kit.add_reference(2)
    kit.scheduler.wait(kit.train().id, WAIT)
    assert "baseline" not in list_cards(kit.project_dir)[0]


def test_kept_patches_give_the_worker_a_cache_folder_and_bring_it_under_its_ceiling(
    kit, monkeypatch, tmp_path
):
    calls = []
    monkeypatch.setattr(segment, "patch_cache_folder", lambda *_: tmp_path / "patches")
    monkeypatch.setattr(segment_predict, "patch_cache_folder", lambda *_: tmp_path / "patches")
    monkeypatch.setattr(segment, "enforce_ceiling", lambda root, keep: calls.append(sorted(keep)))
    monkeypatch.setattr(segment_predict, "enforce_ceiling", lambda root, keep: calls.append(sorted(keep)))
    found = kit.populate(teach=6, unlabelled=1)
    done = kit.scheduler.wait(kit.train(family_id="fake-semantic").id, WAIT)
    assert done.state == "done", (done.error_code, done.error_params)
    assert calls == [sorted(found["taught"])]
    write_current(kit.project_dir, SEGMENTATION, 1)
    assert kit.scheduler.wait(kit.predict().id, WAIT).state == "done"
    assert calls[-1] == sorted(found["taught"])


def test_a_version_of_regions_keeps_the_most_useful_order_without_the_images_kept_to_measure(
    kit, monkeypatch
):
    monkeypatch.setattr(segment, "WRITES_ORDER", True)
    monkeypatch.setattr(segment_state, "WRITES_ORDER", True)
    found = kit.populate(teach=8, unlabelled=3)
    kept = kit.add_reference(2)
    done = kit.scheduler.wait(kit.train(family_id="fake-semantic").id, WAIT)
    assert done.state == "done", (done.error_code, done.error_params)
    order = read_order(kit.project_dir, 1)
    assert order is not None and sorted(image_id for image_id, _ in order) == sorted(found["unlabelled"])
    assert {reason for _, reason in order} == {UNSURE} and not set(kept) & {image_id for image_id, _ in order}


def test_a_matching_family_learns_from_the_masks_and_suggests_masks_for_the_unlabelled(kit, monkeypatch):
    found = kit.populate(teach=6, unlabelled=2)
    family = kit.families.get("ins-matching-ntt")
    kit.families.families["ins-matching-ntt"] = replace(family, requires=("numpy",), components=())
    monkeypatch.setattr(
        operation,
        "worker_spec",
        lambda *args: {**finetune_choice.worker_spec(*args), "test": {"fake": True}},
    )
    done = kit.scheduler.wait(kit.train(family_id="ins-matching-ntt", params={"points_per_side": 8}).id, WAIT)
    assert done.state == "done", (done.error_code, done.error_params)
    card = list_cards(kit.project_dir)[0]
    assert (card["family"], card["approach"]) == ("ins-matching-ntt", "matching")
    assert card["artefact"]["files"][0] == "weights/references.json"
    record = kit.labels.get(kit.pid, found["unlabelled"][0], annotation_type=SEGMENTATION)
    assert {item["kind"] for item in record.suggestions} <= {"mask"}
    assert set(read_answers(kit.project_dir, 1)) == set(found["unlabelled"])


def mark_empty(kit, image_id, absent=()):
    """Mark an image as having no object: complete with no shape, or with classes marked absent."""
    kit.labels.set_shapes(
        kit.pid, image_id, [], 0, annotation_type=SEGMENTATION, complete=not absent, absent=list(absent)
    )


def test_the_images_marked_as_having_no_object_are_checked_and_a_contradiction_becomes_a_check(kit):
    found = kit.populate(teach=6, unlabelled=1)
    empty, partly = kit.add_images(2)
    mark_empty(kit, empty)
    mark_empty(kit, partly, absent=[kit.class_ids[1]])
    done = kit.scheduler.wait(kit.train(params={"score_by_fit": True}).id, WAIT)
    assert done.state == "done", (done.error_code, done.error_params)
    card = list_cards(kit.project_dir)[0]
    assert card["checked"] == {"images": 2, "found": 2} and done.result["checked"] == card["checked"]
    assert set(read_answers(kit.project_dir, 1)) == set(found["unlabelled"])  # a check is not an answer
    first = kit.labels.get(kit.pid, empty, annotation_type=SEGMENTATION)
    assert first.complete and first.objects == () and first.suggestions
    assert all(item["check"] is True and item["kind"] == "mask" for item in first.suggestions)
    second = kit.labels.get(kit.pid, partly, annotation_type=SEGMENTATION)
    assert {item["class"] for item in second.suggestions} == {kit.class_ids[1]}
    unlabelled = kit.labels.get(kit.pid, found["unlabelled"][0], annotation_type=SEGMENTATION)
    assert not any(item.get("check") for item in unlabelled.suggestions)


def region_file(folder, image_id):
    """Write a region file of one class, set on a quarter of an 8 x 8 image."""
    probs = np.zeros((1, 4, 4), dtype=np.float16)
    probs[0, :2, :2] = 0.9
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / f"{image_id}.npz", classes=np.array(["c1"]), probs=probs)


def test_the_levels_count_the_support_images_a_family_by_example_scored_leaving_each_one_out(tmp_path):
    lines = [
        {"image_id": f"i{n}", "w": 8, "h": 8, "objects": [], "absent": [], "complete": True} for n in range(4)
    ]
    reading = segment_state.Reading("region_probs", REGIONS_FOLDER, ["c1"], 0.3, 0.5, 0.5, {}, True)
    run = SimpleNamespace(
        reading=reading, out=tmp_path, validation=lines[:1], trained_on=lines[1:], targets=["t"]
    )
    region_file(tmp_path / f"validation.{REGIONS_FOLDER}", "i0")
    segment.calibrate_levels(run)  # a family that trains writes no support folder
    assert run.calibration["answers"] == 1 and run.calibration["images_left"] == 1
    for line in lines[1:]:
        region_file(tmp_path / f"support.{REGIONS_FOLDER}", line["image_id"])
    segment.calibrate_levels(run)
    assert run.calibration["answers"] == 4 and run.threshold == float("inf")
    region_file(tmp_path / f"support.{REGIONS_FOLDER}", "i0")  # a validation image is not a support image
    with pytest.raises(WorkerProtocol):
        segment.calibrate_levels(run)


MANY = 100
LARGE = (320, 240)  # the masks of every image at once would take more than the bound below
PEAK_BOUND = 11 * 1024 * 1024  # the job peaks at about 6 MB when it reads one image at a time


@pytest.mark.slow
def test_a_job_of_regions_on_a_hundred_images_reads_and_suggests_one_image_at_a_time(kit):
    kit.populate(teach=6, unlabelled=0)
    targets = kit.add_images(MANY, LARGE)
    for image_id in targets[:20]:
        mark_empty(kit, image_id)
    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        done = kit.scheduler.wait(kit.train(family_id="fake-semantic").id, 30 * WAIT)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert done.state == "done", (done.error_code, done.error_params)
    assert len(read_answers(kit.project_dir, 1)) == MANY - 20
    assert list_cards(kit.project_dir)[0]["checked"]["images"] == 20
    last = kit.labels.get(kit.pid, targets[-1], annotation_type=SEGMENTATION)
    assert last.suggestions and {item["kind"] for item in last.suggestions} == {"region"}
    # two classes of 320 x 240 booleans for 100 images are about 15 MB, before any PNG or label
    assert peak < PEAK_BOUND, peak
