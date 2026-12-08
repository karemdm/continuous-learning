import json
import sys
import threading
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np
import pytest

from continuous_learning.core.errors_ml import (
    DerivedSourceMissing,
    FamilyNotTrainable,
    FamilyParamsInvalid,
    ModelNotCurrent,
    ModelNotPredictable,
    NotEnoughExamples,
    WorkerProtocol,
)
from continuous_learning.core.errors_projects import TypeNotAvailable
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.media.image_records import Candidate
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.boxes.boxes import BoxInput
from continuous_learning.labeling.classes.constants import HUMAN
from continuous_learning.labeling.classes.label_index import LabelEntry
from continuous_learning.labeling.classes.review import ReviewOp
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml import derived
from continuous_learning.ml.catalog.components import Components, variant_parts
from continuous_learning.ml.catalog.families import Families, resolve_params
from continuous_learning.ml.detection import detect
from continuous_learning.ml.detection.box_predictions import (
    DEFAULT_NMS_IOU,
    DEFAULT_SCORE_THRESHOLD,
    PredictedBox,
)
from continuous_learning.ml.envs.devices import DeviceProbe
from continuous_learning.ml.models import list_cards, version_dir, write_card
from continuous_learning.ml.promote import make_current
from continuous_learning.ml.runner import Limits
from continuous_learning.ml.versions import list_runs, read_answers, read_order, write_current
from continuous_learning.projects.classes import Classes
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
            self.labels.import_box_reference(self.pid, image_id, self.boxes(0, 1), True, "measure_all")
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


def test_a_training_makes_a_version_with_answers_and_a_card_measured_on_the_reference(kit):
    found = kit.populate(teach=12, references=12, unlabelled=3)
    job = kit.train()
    assert (job.kind, job.lane, job.params["family"]) == ("ml_train", "cpu", "fake-detect")
    done = kit.scheduler.wait(job.id, WAIT)
    assert done.state == "done", (done.error_code, done.error_params)
    assert done.result["model"] == 1 and done.result["counts"] == {
        "classes": 2,
        "support_images": 12,
        "instances": 24,
    }
    card = list_cards(kit.project_dir)[0]
    assert (card["type"], card["family"], card["approach"], card["variant"]) == (
        "detection",
        "fake-detect",
        "finetune",
        "mean",
    )
    assert card["classes"] == kit.class_ids and card["support"]["left_out"] == {}
    assert card["split"]["train"] + card["split"]["validation"] == 12
    measure = card["measure"]
    assert measure["status"] == "measured" and measure["source"] == "reference"
    assert measure["n"] == {"images": 12, "instances": 24} and measure["without_answer"] == 0
    assert 0.0 <= measure["map50"]["value"] <= 1.0 and "map50_95" in measure
    assert card["levels"]["rule"].startswith("likely: box score")
    likely = card["levels"]["likely"]
    assert likely["status"] != "calibrated" and "more_images" in likely  # the hint of what is missing
    assert likely["more_images"] is None or likely["more_images"] >= 1
    assert likely["images_left"] >= 0  # what the project still holds to label
    assert card["licences"] == ["Apache-2.0"] and card["research_only"] is False
    assert card["artefact"]["files"] == ["weights/fake.json"] and card["artefact"]["bytes"] > 0
    assert card["timing"]["device"] == "cpu" and card["timing"]["fit_s"] is not None
    answers = read_answers(kit.project_dir, 1)
    assert set(answers) == set(found["references"]) | set(found["unlabelled"])
    boxes = [item for answer in answers.values() for item in answer["boxes"]]
    assert boxes and {item["level"] for item in boxes} <= {"likely", "uncertain"}
    assert all(item["score"] >= 0.3 for item in boxes)
    held = set(found["references"])
    shown = [item for name, answer in answers.items() if name not in held for item in answer["boxes"]]
    assert (
        card["suggested"]["boxes"]
        == len(shown)
        == card["suggested"]["likely"] + card["suggested"]["uncertain"]
    )
    image = found["unlabelled"][0]
    live = kit.labels.get(kit.pid, image, annotation_type="detection").suggestions  # no version made current
    assert live and {item["model"] for item in live} == {1}
    run = list_runs(kit.project_dir, "detection")[0]
    assert (run["state"], run["model"], run["step"]) == ("done", 1, detect.WRITING)
    assert not (kit.scheduler.workspace.root / "runs" / job.id).exists()


def test_a_family_with_a_region_cache_keeps_the_most_useful_order_of_label(kit, monkeypatch, tmp_path):
    found = kit.populate(teach=4, references=2, unlabelled=3)
    cache = tmp_path / "regions"
    cache.mkdir()
    rows = {**dict.fromkeys(found["taught"], (1.0, 0.0)), **dict.fromkeys(found["references"], (0.0, 1.0))}
    rows.update(zip(found["unlabelled"], [(0.9, 0.1), (0.0, 1.0), (0.5, 0.5)], strict=True))
    for image_id, row in rows.items():
        np.savez(cache / f"{image_id}.npz", vectors=np.asarray([row], dtype=np.float16))
    monkeypatch.setattr(detect, "cache_inputs", lambda *_: {"cache": str(cache)})
    done = kit.scheduler.wait(kit.train().id, WAIT)
    assert done.state == "done", (done.error_code, done.error_params)
    first, middle, near = found["unlabelled"][1], found["unlabelled"][2], found["unlabelled"][0]
    assert read_order(kit.project_dir, 1) == [(first, "variety"), (middle, "variety"), (near, "variety")]


def test_making_the_version_current_writes_box_suggestions_and_predict_refreshes_them(kit):
    found = kit.populate(teach=6, references=2, unlabelled=2)
    kit.scheduler.wait(kit.train().id, WAIT)
    with pytest.raises(ModelNotCurrent):
        detect.submit_predict(kit.scheduler, kit.images, kit.labels, kit.families, kit.devices, kit.pid)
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
    job = detect.submit_predict(
        kit.scheduler, kit.images, kit.labels, kit.families, kit.devices, kit.pid, device="cpu", limits=FAST
    )
    done = kit.scheduler.wait(job.id, WAIT)
    assert done.state == "done", (done.error_code, done.error_params)
    assert done.result["predicted"] == 3 and done.result["current"] is True
    after = kit.labels.get(kit.pid, target, annotation_type="detection").suggestions
    assert {item["run"] for item in after} == {job.id}


def test_an_image_wrongly_marked_as_having_no_object_is_flagged_by_the_next_version(kit):
    found = kit.populate(teach=6, references=2, unlabelled=2)
    person, empty_class, drawn = kit.add_images(3)
    kit.labels.set_boxes(kit.pid, person, [], 0, complete=True)  # "Nothing to find here" by mistake
    kit.labels.set_boxes(kit.pid, empty_class, [], 0, absent=[kit.class_ids[1]])
    kit.labels.set_boxes(kit.pid, drawn, kit.boxes(0), 0, complete=True)
    first = kit.scheduler.wait(kit.train().id, WAIT)
    assert first.state == "done", (first.error_code, first.error_params)
    for image_id in found["unlabelled"]:  # the person reviews the other images
        record = kit.labels.get(kit.pid, image_id, annotation_type="detection")
        ops = [ReviewOp(str(item["id"]), "reject") for item in record.suggestions]
        if ops:
            kit.labels.review(kit.pid, image_id, record.rev, ops, annotation_type="detection")
    second = kit.scheduler.wait(kit.train().id, WAIT)
    assert second.state == "done", (second.error_code, second.error_params)
    assert second.result["checked"]["images"] == 2 and second.result["checked"]["found"] >= 1
    label = kit.labels.get(kit.pid, person, annotation_type="detection")
    assert label.complete is True and label.objects == ()  # the label stays until a person answers
    assert label.suggestions and all(item["check"] and item["model"] == 2 for item in label.suggestions)
    assert all(score >= DEFAULT_SCORE_THRESHOLD for score in (item["score"] for item in label.suggestions))
    marked = kit.labels.get(kit.pid, empty_class, annotation_type="detection").suggestions
    assert {item["class"] for item in marked} <= {kit.class_ids[1]}
    assert kit.labels.get(kit.pid, drawn, annotation_type="detection").suggestions == ()
    assert person not in read_answers(kit.project_dir, 2)
    assert list_cards(kit.project_dir)[0]["checked"] == second.result["checked"]


def test_to_check_lists_the_images_marked_as_having_no_object_only():
    entries = {
        "a": LabelEntry("a", 1, None, None, complete=True),
        "b": LabelEntry("b", 1, None, None, absent=("c001",)),
        "c": LabelEntry("c", 1, None, None, 1, boxes=(("c001", 1),), complete=True),
        "d": LabelEntry("d", 1, None, None, 1, boxes=(("c001", 1),), absent=("c002",)),
        "e": None,
    }
    assert detect.to_check(entries) == ["a", "b"]
    answers = {"a": {"boxes": [{"class": "c002"}]}, "b": {"boxes": [{"class": "c002"}]}}
    assert detect.found_checks(answers, entries) == 1


def test_measuring_again_predicts_on_the_reference_it_has_now_and_keeps_the_card_as_it_was(kit):
    found = kit.populate(teach=6, references=12, unlabelled=2)
    kit.scheduler.wait(kit.train().id, WAIT)
    before = list_cards(kit.project_dir)[0]["measure"]
    for image_id in found["references"][:3]:  # labelled since: they leave the reference
        kit.labels.set_boxes(kit.pid, image_id, kit.boxes(0), 0)
    job = detect.submit_measure(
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


handed: list[object] = []  # the components given to the worker by ``spy_on_worker_spec``
REAL_WORKER_SPEC = detect.worker_spec


def spy_on_worker_spec(job_id, family, variant, device, operation, params, component, inputs):
    handed.append(component)
    return REAL_WORKER_SPEC(job_id, family, variant, device, operation, params, component, inputs)


def test_measuring_again_hands_the_networks_of_the_version_to_the_worker(kit, monkeypatch):
    kit.populate(teach=6, references=12, unlabelled=0)
    kit.scheduler.wait(kit.train().id, WAIT)
    handed.clear()
    monkeypatch.setattr(detect, "component_specs", lambda *_: {"model": {"id": "net"}})
    monkeypatch.setattr(detect, "worker_spec", spy_on_worker_spec)
    job = detect.submit_measure(
        kit.scheduler, kit.images, kit.labels, kit.families, kit.devices, kit.pid, "detection", 1, "cpu", FAST
    )
    done = kit.scheduler.wait(job.id, WAIT)
    assert done.state == "done", (done.error_code, done.error_params)
    assert handed == [{"model": {"id": "net"}}]


def test_a_cancelled_measure_again_changes_nothing(kit):
    kit.populate(teach=6, references=12, unlabelled=0)
    kit.scheduler.wait(kit.train().id, WAIT)
    job = detect.submit_measure(
        kit.scheduler, kit.images, kit.labels, kit.families, kit.devices, kit.pid, "detection", 1, "cpu", FAST
    )
    kit.scheduler.cancel(job.id)
    kit.scheduler.wait(job.id, WAIT)
    assert "measured_again" not in list_cards(kit.project_dir)[0]


def test_a_prediction_after_another_version_became_current_writes_nothing(kit, monkeypatch):
    kit.populate(teach=6, references=0, unlabelled=2)
    kit.scheduler.wait(kit.train().id, WAIT)
    write_current(kit.project_dir, "detection", 1)
    monkeypatch.setattr(detect, "writes_suggestions", lambda *_: False)
    job = detect.submit_predict(kit.scheduler, kit.images, kit.labels, kit.families, kit.devices, kit.pid)
    done = kit.scheduler.wait(job.id, WAIT)
    assert done.result["suggested"] == 0 and done.result["current"] is False


def test_trainings_are_refused_before_queueing_when_they_cannot_run(kit):
    with pytest.raises(NotEnoughExamples):
        kit.train()
    kit.populate(teach=2, references=0, unlabelled=0)
    with pytest.raises(FamilyNotTrainable):
        kit.train(family_id="cls-finetune-timm")
    with pytest.raises(FamilyParamsInvalid):
        kit.train(variant_id="huge")
    with pytest.raises(FamilyParamsInvalid):
        kit.train(params={"score_threshold": 2})
    with pytest.raises(TypeNotAvailable):
        kit.train(annotation_type="classification")
    assert kit.scheduler.list() == []
    assert kit.train(variant_id="mean").params["variant"] == "mean"


def test_a_cancel_makes_no_version(kit):
    kit.populate(teach=4, references=0, unlabelled=20)
    job = kit.train(params={"delay_ms": 200})
    while not list_runs(kit.project_dir):
        threading.Event().wait(0.02)
    threading.Event().wait(0.5)
    kit.scheduler.cancel(job.id)
    done = kit.scheduler.wait(job.id, WAIT)
    assert done.state == "cancelled"
    assert list_cards(kit.project_dir) == [] and list_runs(kit.project_dir)[0]["state"] == "cancelled"


def test_a_worker_that_breaks_the_file_fails_the_job_and_is_logged(kit, monkeypatch):
    kit.populate(teach=4, references=0, unlabelled=1)

    monkeypatch.setattr(detect, "read_boxes", broken_reader)
    done = kit.scheduler.wait(kit.train().id, WAIT)
    assert done.state == "failed" and done.error_code == "worker_protocol"
    assert list_runs(kit.project_dir)[0]["state"] == "failed"


def broken_reader(*_):
    raise WorkerProtocol("boxes.jsonl line 1: not JSON")


def test_an_unreadable_image_is_a_warning_and_a_reference_without_answer_is_counted(kit):
    found = kit.populate(teach=4, references=2, unlabelled=0)
    record = kit.images.load(kit.pid)[found["references"][0]]
    kit.images.original_path(found["references"][0], record.extension).write_bytes(b"")
    done = kit.scheduler.wait(kit.train().id, WAIT)
    assert done.state == "done", (done.error_code, done.error_params)
    card = list_cards(kit.project_dir)[0]
    assert card["warnings"] == 1 and card["measure"]["without_answer"] == 1
    assert card["measure"]["status"] == "not_enough_data"  # a single reference image: below the floor


def test_a_version_without_artefact_does_not_measure_again(kit):
    kit.populate(teach=2, references=0, unlabelled=0)
    (version_dir(kit.project_dir, 1)).mkdir(parents=True)
    card = {"type": "detection", "family": "fake-detect", "variant": "mean", "params": {}, "artefact": {}}
    write_card(kit.project_dir, 1, card)
    with pytest.raises(ModelNotPredictable):
        detect.submit_measure(
            kit.scheduler, kit.images, kit.labels, kit.families, kit.devices, kit.pid, "detection", 1
        )


def test_a_version_without_artefact_or_of_another_family_does_not_predict(kit):
    kit.populate(teach=2, references=0, unlabelled=0)
    (version_dir(kit.project_dir, 1)).mkdir(parents=True)
    card = {"type": "detection", "family": "fake-detect", "variant": "mean", "params": {}, "artefact": {}}
    write_card(kit.project_dir, 1, card)
    write_current(kit.project_dir, "detection", 1)
    with pytest.raises(ModelNotPredictable):
        detect.submit_predict(kit.scheduler, kit.images, kit.labels, kit.families, kit.devices, kit.pid)


def test_answers_keep_the_threshold_and_the_level():
    choice = detect.DetectChoice(
        Families().get("fake-detect"), {"id": "mean"}, "cpu", {"score_threshold": 0.5}
    )
    boxes = {
        "a": [PredictedBox("c1", (0.1, 0.1, 0.2, 0.2), 0.9), PredictedBox("c1", (0.6, 0.6, 0.2, 0.2), 0.4)]
    }
    answers = detect.answers_from(boxes, choice, 0.8, 3, "j1")
    assert answers == {
        "a": {
            "boxes": [{"class": "c1", "bbox": [0.1, 0.1, 0.2, 0.2], "score": 0.9, "level": "likely"}],
            "model": 3,
            "run": "j1",
        }
    }
    assert choice.nms_iou == 0.5
    assert detect.level_counts(answers, {}) == {"likely": 1, "uncertain": 0}
    kept = LabelEntry("a", 0, None, None, reference="box_reference")
    assert detect.level_counts(answers, {"a": kept}) == {"likely": 0, "uncertain": 0}
    assert detect.reviewable_images(answers, {}) == 1 and detect.reviewable_images(answers, {"a": kept}) == 0


def test_answers_leave_out_an_uncertain_part_of_a_better_box_of_its_class():
    choice = detect.DetectChoice(
        Families().get("fake-detect"), {"id": "mean"}, "cpu", {"score_threshold": 0.3}
    )
    person = PredictedBox("c1", (0.2, 0.1, 0.3, 0.8), 0.7)
    legs = PredictedBox("c1", (0.22, 0.5, 0.26, 0.38), 0.4)
    answers = detect.answers_from({"a": [person, legs]}, choice, 0.8, 3, "j1")
    assert [item["bbox"] for item in answers["a"]["boxes"]] == [[0.2, 0.1, 0.3, 0.8]]
    assert detect.level_counts(answers, {}) == {"likely": 0, "uncertain": 1}


def test_licences_leave_out_none_and_keep_research_only():
    family = Families().get("fake-detect")
    assert detect.licences_of(family) == (["Apache-2.0"], False)
    research = type(family)(
        **{**vars(family), "licence": {"code": "MIT", "weights": "CC-BY-NC", "research_only": True}}
    )
    assert detect.licences_of(research) == (["MIT", "CC-BY-NC"], True)


def test_only_detectors_that_train_in_a_worker_are_detectors():
    families = Families()
    assert detect.is_detector(families.get("fake-detect"))
    assert not detect.is_detector(families.get("fake-memory"))
    assert not detect.is_detector(families.get("cls-finetune-timm"))
    assert json.dumps(detect.to_suggest({"a": None})) == '["a"]'


def test_an_image_labelled_in_another_type_is_still_to_suggest_for_the_boxes(kit):
    """The labels of two types are separate: a class of images (Normal, Defect...) never answers for boxes."""
    unlabelled = kit.add_images(3)
    other = kit.classes.add(kit.pid, "Defect", annotation_type="classification").id
    for image_id in unlabelled[:2]:
        kit.labels.set_class(kit.pid, image_id, other, 0, annotation_type="classification")
    entries = detect.open_entries(kit.labels, kit.pid, "detection")
    assert sorted(detect.to_suggest(entries)) == sorted(unlabelled)
    assert detect.to_check(entries) == []


def test_the_learn_state_of_boxes_counts_boxes_per_class_and_the_images_since_the_last_version(kit):
    empty = detect.box_learn_state(kit.images, kit.labels, kit.pid, "detection")
    assert (empty.unit, empty.support, empty.can_learn, empty.latest) == ("boxes", 0, False, None)
    assert empty.per_class == dict.fromkeys(kit.class_ids, 0) and empty.min_classes == detect.MIN_CLASSES
    kit.populate(teach=3, references=4, unlabelled=0)
    (one,) = kit.add_images(1)
    kit.labels.set_boxes(kit.pid, one, kit.boxes(0, 0), 0, complete=True)
    state = detect.box_learn_state(kit.images, kit.labels, kit.pid, "detection")
    assert state.per_class == {kit.class_ids[0]: 5, kit.class_ids[1]: 3}  # reference boxes never count
    assert (state.support, state.classes_ready, state.can_learn) == (4, 2, True)
    assert kit.scheduler.wait(kit.train().id, WAIT).state == "done"
    (two,) = kit.add_images(1)
    kit.labels.set_boxes(kit.pid, two, kit.boxes(1), 0, complete=True)
    after = detect.box_learn_state(kit.images, kit.labels, kit.pid, "detection")
    assert (after.latest, after.new_since_last) == (1, 1)


def matching_choice(params=None):
    """The choice of a det-matching-ntt training on the CPU, without probing the ML Python."""
    family = Families().get("det-matching-ntt")
    variant = family.variants[0]
    values = resolve_params(family, params or {}, "cpu")
    return detect.DetectChoice(family, variant, "cpu", values, variant_parts(Components(), variant))


def test_a_parameter_left_at_auto_takes_the_value_the_family_tuned():
    choice = matching_choice()
    assert (choice.score_threshold, choice.nms_iou) == (DEFAULT_SCORE_THRESHOLD, DEFAULT_NMS_IOU)
    tuned = replace(choice, tuned={"score_threshold": 0.65, "nms_iou": 0.3})
    assert (tuned.score_threshold, tuned.nms_iou) == (0.65, 0.3)
    fixed = replace(matching_choice({"score_threshold": "0.4"}), tuned={"score_threshold": 0.65})
    assert fixed.score_threshold == 0.4


def test_a_matching_worker_gets_both_networks_and_its_cache_folders(tmp_path, monkeypatch):
    choice = matching_choice()
    monkeypatch.setattr(detect, "ensure_weights", lambda root, component, variant, *rest: root / variant.id)
    context = type("Context", (), {"progress": None, "cancelled": None})()
    specs = detect.component_specs(tmp_path, choice, False, context)
    assert specs["sam"]["model"].endswith("sam2.1_hiera_t.yaml") and specs["sam"]["size"] == 1024
    assert specs["dino"]["model"].startswith("vit_small") and specs["dino"]["size"] == detect.DENSE_SIZE
    assert specs["dino"]["weights"] == str(tmp_path / "vits14")
    folders = detect.cache_inputs(tmp_path, choice)
    assert Path(folders["cache"]).name == "sam21-tiny_p16_dinov2-vits14-448"
    assert Path(folders["sam_cache"]) == tmp_path / "cache" / "sam" / "sam21" / "tiny"
    detect.keep_sam_cache(tmp_path, choice, [])
    plain = replace(choice, parts=())
    assert (
        detect.cache_inputs(tmp_path, plain) == {}
        and detect.component_specs(tmp_path, plain, False, context) == {}
    )


def test_a_detector_worker_gets_its_architecture_and_the_input_size_of_its_variant(tmp_path, monkeypatch):
    family = Families().get("det-finetune-rfdetr")
    variant = next(item for item in family.variants if item["id"] == "base")
    choice = detect.DetectChoice(family, variant, "cpu", {}, variant_parts(Components(), variant))
    monkeypatch.setattr(detect, "ensure_weights", lambda root, component, variant, *rest: root / variant.id)
    context = type("Context", (), {"progress": None, "cancelled": None})()
    (spec,) = detect.component_specs(tmp_path, choice, False, context).values()
    assert set(detect.component_specs(tmp_path, choice, False, context)) == {detect.DETECTOR_ROLE}
    assert spec["size"] == 560 and "resolution" not in spec["config"]
    assert spec["config"]["backbone_config"]["patch_size"] == 14 and spec["weights"] == str(tmp_path / "base")
    assert detect.cache_inputs(tmp_path, choice) == {}


seen_inputs: list[dict] = []  # what ``spy_on_inputs`` read when the worker spec was made


def spy_on_inputs(job_id, family, variant, device, operation, params, component, inputs):
    given = inputs.get("validation_dataset")
    rows = Path(given).read_text(encoding="utf-8").splitlines() if given else []
    seen_inputs.append({**inputs, "rows": [json.loads(row) for row in rows]})
    return REAL_WORKER_SPEC(job_id, family, variant, device, operation, params, component, inputs)


def test_only_a_family_that_trains_gets_the_boxes_of_the_validation_images(kit, monkeypatch):
    kit.populate(teach=12, references=2, unlabelled=1)
    monkeypatch.setattr(detect, "worker_spec", spy_on_inputs)
    seen_inputs.clear()
    monkeypatch.setattr(detect, "FINETUNE", "another approach")
    assert kit.scheduler.wait(kit.train().id, WAIT).state == "done"
    monkeypatch.setattr(detect, "FINETUNE", Families().get("fake-detect").approach)  # it trains
    assert kit.scheduler.wait(kit.train().id, WAIT).state == "done"
    plain, trained = seen_inputs
    assert "validation_dataset" not in plain
    assert {row["image_id"] for row in trained["rows"]} == {item["id"] for item in trained["validation"]}
    assert all(row["objects"] for row in trained["rows"])


def test_warm_start_picks_the_current_version_of_the_same_family_variant_and_classes(kit):
    classes = list(kit.class_ids)
    card = {"type": "detection", "family": "fake-detect", "variant": "mean", "classes": classes}
    write_card(kit.project_dir, 1, {**card, "artefact": {"files": ["weights/model.npz"]}})
    family = Families().get("fake-detect")
    asked = detect.DetectChoice(family, {"id": "mean"}, "cpu", {"warm_start": True})
    assert detect.warm_start(kit.project_dir, "detection", asked, classes) is None  # no current version
    write_current(kit.project_dir, "detection", 1)
    assert detect.warm_start(kit.project_dir, "detection", asked, classes) == 1
    assert detect.warm_start(kit.project_dir, "detection", asked, classes[::-1]) is None
    other = detect.DetectChoice(family, {"id": "other"}, "cpu", {"warm_start": True})
    assert detect.warm_start(kit.project_dir, "detection", other, classes) is None
    off = detect.DetectChoice(family, {"id": "mean"}, "cpu", {})
    assert detect.warm_start(kit.project_dir, "detection", off, classes) is None
    write_card(kit.project_dir, 2, card)  # no weights
    write_current(kit.project_dir, "detection", 2)
    assert detect.warm_start(kit.project_dir, "detection", asked, classes) is None
    write_current(kit.project_dir, "detection", 7)  # a current version that is gone
    assert detect.warm_start(kit.project_dir, "detection", asked, classes) is None


def test_a_warm_start_gives_the_worker_the_weights_and_the_card_its_number(kit, monkeypatch):
    kit.populate(teach=12, references=2, unlabelled=1)
    assert kit.scheduler.wait(kit.train().id, WAIT).state == "done"
    monkeypatch.setattr(detect, "worker_spec", spy_on_inputs)
    monkeypatch.setattr(detect, "warm_start", lambda *_: 1)
    seen_inputs.clear()
    assert kit.scheduler.wait(kit.train().id, WAIT).state == "done"
    first = version_dir(kit.project_dir, 1)
    assert Path(seen_inputs[0]["start_weights"]).parent == (first / "weights")
    assert [card["warm_start"] for card in list_cards(kit.project_dir, "detection")] == [None, 1]


def support_as_drawn(original, folder, name, classes, images, project_id, ids):
    """Stand in for ``detect.predicted``: the held-out support boxes are the boxes the person drew."""
    if name != detect.SUPPORT_FILE:
        return original(folder, name, classes, images, project_id, ids)
    text = (folder.parent / detect.VIEW_FILE).read_text(encoding="utf-8")
    lines = [json.loads(row) for row in text.splitlines() if row.strip()]
    return {
        line["image_id"]: [PredictedBox(item["class"], tuple(item["bbox"]), 0.99) for item in line["objects"]]
        for line in lines
    }


def test_the_held_out_support_boxes_calibrate_the_levels_with_the_validation(kit, monkeypatch):
    kit.populate(teach=30, references=4, unlabelled=2)
    monkeypatch.setattr(detect, "predicted", partial(support_as_drawn, detect.predicted))
    done = kit.scheduler.wait(kit.train().id, WAIT)
    assert done.state == "done", (done.error_code, done.error_params)
    levels = list_cards(kit.project_dir)[0]["levels"]
    assert levels["likely"]["status"] == "calibrated" and levels["likely"]["answers"] >= 10
    assert "more_images" not in levels["likely"]
    assert levels["likely_from"] is not None and "leaving each image out" in levels["rule"]


def test_clean_all_applies_the_threshold_and_the_suppression_of_the_choice():
    choice = detect.DetectChoice(
        Families().get("fake-detect"), {"id": "mean"}, "cpu", {"score_threshold": 0.5, "nms_iou": 0.5}
    )
    boxes = {
        "a": [
            PredictedBox("c1", (0.1, 0.1, 0.2, 0.2), 0.9),
            PredictedBox("c1", (0.1, 0.1, 0.2, 0.21), 0.8),
            PredictedBox("c1", (0.6, 0.6, 0.2, 0.2), 0.4),
        ],
        "b": [],
    }
    assert detect.clean_all(boxes, choice) == {"a": [boxes["a"][0]], "b": []}


def test_a_dfine_worker_gets_its_component_id_and_640_px(tmp_path, monkeypatch):
    family = Families().get("det-finetune-dfine")
    variant = next(item for item in family.variants if item["id"] == "nano")
    choice = detect.DetectChoice(family, variant, "cpu", {}, variant_parts(Components(), variant))
    monkeypatch.setattr(detect, "ensure_weights", lambda root, component, variant, *rest: root / variant.id)
    context = type("Context", (), {"progress": None, "cancelled": None})()
    spec = detect.component_specs(tmp_path, choice, False, context)[detect.DETECTOR_ROLE]
    assert (spec["id"], spec["size"], spec["std"]) == ("dfine", 640, [1.0, 1.0, 1.0])
    assert spec["config"]["feat_strides"] == [16, 32] and "resolution" not in spec["config"]


def test_an_owlv2_worker_gets_its_architecture_and_a_region_cache_named_after_variant_and_size(
    tmp_path, monkeypatch
):
    family = Families().get("det-matching-owlv2")
    variant = next(item for item in family.variants if item["id"] == "large")
    choice = detect.DetectChoice(family, variant, "cpu", {}, variant_parts(Components(), variant))
    monkeypatch.setattr(detect, "ensure_weights", lambda root, component, variant, *rest: root / variant.id)
    context = type("Context", (), {"progress": None, "cancelled": None})()
    spec = detect.component_specs(tmp_path, choice, False, context)[detect.DETECTOR_ROLE]
    assert (spec["id"], spec["size"], spec["weights"]) == ("owlv2", 1008, str(tmp_path / "large"))
    assert spec["config"]["vision_config"]["patch_size"] == 14 and "resolution" not in spec["config"]
    assert detect.cache_inputs(tmp_path, choice) == {
        "cache": str(tmp_path / detect.MATCHING_CACHE / "owlv2-large-1008")
    }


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


def test_a_derived_training_follows_the_region_version_and_inherits_its_licence(kit):
    kit.populate(teach=12, references=12, unlabelled=3)
    add_region_version(kit)
    done = kit.scheduler.wait(kit.train(family_id="det-derived-regions").id, WAIT)
    assert done.state == "done", (done.error_code, done.error_params)
    card = [item for item in list_cards(kit.project_dir) if item["type"] == "detection"][0]
    assert (card["family"], card["approach"]) == ("det-derived-regions", "derived")
    assert card["source"]["model"] == 1 and card["source"]["family"] == "fake-semantic"
    assert set(card["source"]["class_map"]) == set(kit.class_ids)
    assert "MIT" in card["licences"] and "Apache-2.0" in card["licences"]
    measure = card["measure"]
    assert measure["status"] == "measured" and measure["n"]["images"] == 12
    assert 0.0 <= measure["map50"]["value"] <= 1.0
    assert card["suggested"]["boxes"] > 0
    assert not derived.stale(kit.project_dir, kit.families, card)


def test_a_derived_version_is_stale_when_the_region_version_changes(kit):
    kit.populate(teach=12, references=12, unlabelled=2)
    add_region_version(kit)
    done = kit.scheduler.wait(kit.train(family_id="det-derived-regions").id, WAIT)
    assert done.state == "done"
    card = [item for item in list_cards(kit.project_dir) if item["type"] == "detection"][0]
    newer = dict(list_cards(kit.project_dir, "segmentation")[0])
    newer.pop("number"), newer.pop("format_version")
    folder = version_dir(kit.project_dir, 7) / "weights"
    folder.mkdir(parents=True)
    (folder / "fake.json").write_text("{}", encoding="utf-8")
    write_card(kit.project_dir, 7, newer)
    write_current(kit.project_dir, "segmentation", 7)
    assert derived.stale(kit.project_dir, kit.families, card)


def test_the_current_derived_version_predicts_again_on_its_recorded_source(kit):
    found = kit.populate(teach=12, references=12, unlabelled=3)
    add_region_version(kit)
    done = kit.scheduler.wait(kit.train(family_id="det-derived-regions").id, WAIT)
    number = done.result["model"]
    write_current(kit.project_dir, "detection", number)
    job = detect.submit_predict(kit.scheduler, kit.images, kit.labels, kit.families, kit.devices, kit.pid)
    again = kit.scheduler.wait(job.id, WAIT)
    assert again.state == "done", (again.error_code, again.error_params)
    assert again.result["predicted"] == len(found["unlabelled"]) + len(found["references"])


def test_a_derived_training_without_a_region_version_is_refused_with_the_reason(kit):
    kit.populate(teach=4, references=0, unlabelled=0)
    with pytest.raises(DerivedSourceMissing) as error:
        kit.train(family_id="det-derived-regions")
    assert error.value.params["reason"] == "no_version"


def test_a_derived_training_needs_a_class_with_the_name_of_a_box_class(kit):
    kit.populate(teach=4, references=0, unlabelled=0)
    add_region_version(kit, names=("Stain", "Rust"))
    with pytest.raises(DerivedSourceMissing) as error:
        kit.train(family_id="det-derived-regions")
    assert error.value.params["reason"] == "no_common_class"
