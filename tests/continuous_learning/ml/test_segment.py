import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from continuous_learning.core.errors_ml import (
    FamilyNotTrainable,
    ModelNotCurrent,
    ModelNotFound,
    ModelNotPredictable,
    NotEnoughExamples,
    WorkerProtocol,
)
from continuous_learning.core.errors_projects import TypeNotAvailable
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.media.image_records import Candidate
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.labels import Labels
from continuous_learning.labeling.shapes.mask_review import MaskGuess
from continuous_learning.labeling.shapes.shapes import MASK, POLYGON, ShapeInput
from continuous_learning.ml import segment
from continuous_learning.ml.catalog.families import Families
from continuous_learning.ml.core.runner import Limits
from continuous_learning.ml.detection import finetune_choice
from continuous_learning.ml.embeddings.ranking import UNSURE
from continuous_learning.ml.envs.devices import DeviceProbe
from continuous_learning.ml.mask_predictions import REGIONS_FOLDER
from continuous_learning.ml.segment_measure import read_views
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
from continuous_learning.projects.projects import Projects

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
            self.labels.import_shape_reference(
                self.pid, image_id, self.shapes(), True, "measure_all", annotation_type=SEGMENTATION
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
        return segment.submit_predict(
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


def test_a_prediction_after_another_version_became_current_writes_nothing(kit, monkeypatch):
    kit.populate(teach=6, unlabelled=2)
    kit.scheduler.wait(kit.train().id, WAIT)
    write_current(kit.project_dir, SEGMENTATION, 1)
    monkeypatch.setattr(segment, "writes_suggestions", lambda *_: False)
    done = kit.scheduler.wait(kit.predict().id, WAIT)
    assert done.result["suggested"] == 0 and done.result["current"] is False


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

    monkeypatch.setattr(segment, "check_files", refuse)
    done = kit.scheduler.wait(kit.train().id, WAIT)
    assert done.state == "failed" and done.error_code == "worker_protocol"
    assert list_cards(kit.project_dir) == [] and list_runs(kit.project_dir)[0]["state"] == "failed"


def test_the_family_output_and_the_segmenters_are_told_from_the_manifest():
    families = Families()
    assert segment.output_of(families.get("fake-instance")) == "instance_masks"
    assert segment.output_of(families.get("fake-semantic")) == "region_probs"
    assert segment.output_of(families.get("fake-detect")) is None
    assert segment.is_segmenter(families.get("fake-instance")) and segment.is_segmenter(
        families.get("fake-semantic")
    )
    assert not segment.is_segmenter(families.get("fake-detect"))
    assert not segment.is_segmenter(families.get("int-sam21"))


def test_guesses_of_a_region_file_are_a_region_per_class_with_the_mean_probability(tmp_path):
    probs = np.zeros((2, 4, 4), dtype=np.float16)
    probs[0, :, :2] = 0.9
    probs[1, 2:, 2:] = 0.7
    folder = tmp_path / REGIONS_FOLDER
    folder.mkdir()
    np.savez(folder / "a.npz", classes=np.array(["c1", "c2"]), probs=probs)
    reading = segment.Reading(
        "region_probs", REGIONS_FOLDER, ["c1", "c2", "c3"], 0.3, 0.5, 0.5, {"c2": 0.8}, True
    )
    found = segment.guesses_of(folder / "a.npz", reading, (8, 8), 0.8)
    assert [(item.class_id, round(item.score, 2), item.level) for item in found] == [("c1", 0.9, "likely")]
    softer = segment.Reading("region_probs", REGIONS_FOLDER, ["c1", "c2", "c3"], 0.3, 0.5, 0.5, {}, False)
    both = segment.guesses_of(folder / "a.npz", softer, (8, 8), 0.0)
    assert [(item.class_id, item.level) for item in both] == [("c1", "uncertain"), ("c2", "uncertain")]
    assert isinstance(both[0], MaskGuess) and both[0].mask.shape == (8, 8)


def test_the_summary_of_an_answer_keeps_the_box_and_the_area_but_no_pixels():
    mask = np.zeros((10, 20), dtype=bool)
    mask[2:6, 5:15] = True
    summary = segment.summary_of([MaskGuess("c1", mask, 0.5, "likely")], 3, "j1")
    assert summary == {
        "masks": [
            {"class": "c1", "score": 0.5, "level": "likely", "bbox": [0.25, 0.2, 0.5, 0.4], "area": 0.2}
        ],
        "model": 3,
        "run": "j1",
    }


def test_the_learn_state_counts_the_objects_of_the_images_marked_complete(kit):
    empty = segment.segment_learn_state(kit.images, kit.labels, kit.pid, SEGMENTATION)
    assert (empty.unit, empty.can_learn, empty.support, empty.latest) == ("objects", False, 0, None)
    kit.populate(teach=3, unlabelled=1)
    state = segment.segment_learn_state(kit.images, kit.labels, kit.pid, SEGMENTATION)
    assert state.per_class == dict.fromkeys(kit.class_ids, 3)
    assert (state.support, state.classes_ready, state.can_learn, state.new_since_last) == (3, 2, True, 0)
    kit.scheduler.wait(kit.train().id, WAIT)
    kit.populate(teach=2, unlabelled=0)
    later = segment.segment_learn_state(kit.images, kit.labels, kit.pid, SEGMENTATION)
    assert (later.latest, later.support, later.new_since_last) == (1, 5, 2)
    with pytest.raises(TypeNotAvailable):
        segment.segment_learn_state(kit.images, kit.labels, kit.pid, "classification")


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
    monkeypatch.setattr(segment, "enforce_ceiling", lambda root, keep: calls.append(sorted(keep)))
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
    found = kit.populate(teach=8, unlabelled=3)
    kept = kit.add_reference(2)
    done = kit.scheduler.wait(kit.train(family_id="fake-semantic").id, WAIT)
    assert done.state == "done", (done.error_code, done.error_params)
    order = read_order(kit.project_dir, 1)
    assert order is not None and sorted(image_id for image_id, _ in order) == sorted(found["unlabelled"])
    assert {reason for _, reason in order} == {UNSURE} and not set(kept) & {image_id for image_id, _ in order}


def test_no_order_is_kept_while_it_is_off_nor_for_a_version_of_objects(kit, monkeypatch):
    assert segment.WRITES_ORDER is False  # the replay found no steady saving (docs/models/segmentation.md)
    kit.populate(teach=6, unlabelled=2)
    monkeypatch.setattr(segment, "WRITES_ORDER", True)
    kit.scheduler.wait(kit.train().id, WAIT)
    assert read_order(kit.project_dir, 1) is None
    monkeypatch.setattr(segment, "WRITES_ORDER", False)
    kit.scheduler.wait(kit.train(family_id="fake-semantic").id, WAIT)
    assert read_order(kit.project_dir, 2) is None


def test_measuring_again_predicts_on_the_reference_it_has_now_and_keeps_the_card_as_it_was(kit):
    kit.populate(teach=6, unlabelled=1)
    held = kit.add_reference(12)
    kit.scheduler.wait(kit.train().id, WAIT)
    before = list_cards(kit.project_dir)[0]["measure"]
    for image_id in held[:3]:  # labelled since: they leave the reference
        kit.labels.set_shapes(kit.pid, image_id, kit.shapes(), 0, annotation_type=SEGMENTATION)
    answers = read_answers(kit.project_dir, 1)
    job = segment.submit_measure(
        kit.scheduler,
        kit.images,
        kit.labels,
        kit.families,
        kit.devices,
        kit.pid,
        SEGMENTATION,
        1,
        "cpu",
        FAST,
    )
    assert (job.kind, job.params["model"]) == ("ml_measure", 1)
    done = kit.scheduler.wait(job.id, WAIT)
    assert done.state == "done", (done.error_code, done.error_params)
    after = list_cards(kit.project_dir)[0]
    assert before["n"]["images"] == 12 and after["measure"]["n"]["images"] == 9
    assert after["measured_again"] and "measured_again" not in before
    assert {item["image_id"] for item in read_views(kit.project_dir, 1)} == set(held[3:])
    assert read_answers(kit.project_dir, 1) == answers  # no answer changes


def test_a_cancelled_measure_again_of_a_segmentation_version_changes_nothing(kit):
    kit.populate(teach=6, unlabelled=0)
    kit.add_reference(12)
    kit.scheduler.wait(kit.train().id, WAIT)
    job = segment.submit_measure(
        kit.scheduler,
        kit.images,
        kit.labels,
        kit.families,
        kit.devices,
        kit.pid,
        SEGMENTATION,
        1,
        "cpu",
        FAST,
    )
    kit.scheduler.cancel(job.id)
    kit.scheduler.wait(job.id, WAIT)
    assert "measured_again" not in list_cards(kit.project_dir)[0]


def test_a_version_that_does_not_exist_cannot_be_measured_again(kit):
    kit.populate(teach=6, unlabelled=0)
    kit.scheduler.wait(kit.train().id, WAIT)
    with pytest.raises(ModelNotFound):
        segment.submit_measure(
            kit.scheduler, kit.images, kit.labels, kit.families, kit.devices, kit.pid, SEGMENTATION, 9, "cpu"
        )


def test_a_matching_family_learns_from_the_masks_and_suggests_masks_for_the_unlabelled(kit, monkeypatch):
    found = kit.populate(teach=6, unlabelled=2)
    family = kit.families.get("ins-matching-ntt")
    kit.families.families["ins-matching-ntt"] = replace(family, requires=("numpy",), components=())
    monkeypatch.setattr(
        segment, "worker_spec", lambda *args: {**finetune_choice.worker_spec(*args), "test": {"fake": True}}
    )
    done = kit.scheduler.wait(kit.train(family_id="ins-matching-ntt", params={"points_per_side": 8}).id, WAIT)
    assert done.state == "done", (done.error_code, done.error_params)
    card = list_cards(kit.project_dir)[0]
    assert (card["family"], card["approach"]) == ("ins-matching-ntt", "matching")
    assert card["artefact"]["files"][0] == "weights/references.json"
    record = kit.labels.get(kit.pid, found["unlabelled"][0], annotation_type=SEGMENTATION)
    assert {item["kind"] for item in record.suggestions} <= {"mask"}
    assert set(read_answers(kit.project_dir, 1)) == set(found["unlabelled"])
