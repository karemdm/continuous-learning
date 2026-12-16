"""Tests of anomaly.learn."""

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from continuous_learning.core.errors_ml import FamilyNotTrainable, NotEnoughNormal
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.media.image_records import Candidate
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.classes.review import ReviewOp
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.anomaly import learn as anomaly_learn
from continuous_learning.ml.anomaly import scores as anomaly_scores
from continuous_learning.ml.anomaly.anomaly import MIN_NORMAL, Levels, Threshold
from continuous_learning.ml.anomaly.choice import choose
from continuous_learning.ml.anomaly.compare_anomaly import read_reference_scores
from continuous_learning.ml.anomaly.learn import (
    MIN_NORMAL_TO_LEARN,
    NEED_NORMAL,
    NEED_NORMAL_FOR_SUGGESTIONS,
    learn_state,
    minimum_normal,
    normal_class,
    submit_learn,
)
from continuous_learning.ml.anomaly.threshold_choice import write_choice
from continuous_learning.ml.catalog.families import Families
from continuous_learning.ml.envs.devices import DeviceProbe
from continuous_learning.ml.versions.models import list_cards
from continuous_learning.ml.versions.versions import list_runs, read_answers, read_order
from continuous_learning.projects.classes import Classes
from continuous_learning.projects.project_models import ANOMALY
from continuous_learning.projects.projects import Projects

FAKE_ANOMALY = Path(__file__).parents[1] / "fake_anomaly.py"


TYPE = ANOMALY


def anomaly_families():
    """The in-tree catalogue where ``ano-anomalydino`` runs the fake anomaly worker on the fake component."""
    families = Families()
    real = families.families["ano-anomalydino"]
    properties = dict(real.params["properties"])
    properties["delay_ms"] = {"type": "integer", "minimum": 0, "maximum": 5000, "default": 0}
    families.families[real.id] = replace(
        real,
        params={**real.params, "properties": properties},
        worker=FAKE_ANOMALY,
        requires=(),
        components=("fakenet",),
        variants=({"id": "tiny", "label": "Tiny", "default_for": ["cpu"]},),
    )
    return families


def write_part(path, seed, defect=False):
    rng = np.random.default_rng(seed)
    pixels = np.full((32, 32, 3), 120.0) + rng.normal(0, 4, size=(32, 32, 3))
    if defect:
        pixels[8:24, 8:24] = (240, 20, 20)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8)).save(path)
    return path


class AnomalyKit:
    """A project of the anomaly type: parts in folders, Normal views and some defects, the fake worker."""

    def __init__(self, workspace, components, folder):
        self.projects = Projects(workspace)
        self.images = Images(self.projects)
        self.labels = Labels(self.projects, self.images)
        self.classes = Classes(self.projects, self.labels.count_class)
        self.scheduler = Scheduler(workspace)
        self.scheduler.start()
        self.components = components
        self.devices = DeviceProbe(Path(sys.executable), [])
        self.families = anomaly_families()
        self.folder = folder
        self.pid = self.projects.create("Parts").id
        self.projects.add_type(self.pid, TYPE)
        project = self.projects.get(self.pid)
        self.normal = normal_class(project)
        self.defect = next(item.id for item in project.classes_of(TYPE) if not item.reserved)

    @property
    def project_dir(self):
        return self.projects.path_of(self.pid)

    def add(self, name, part, seed, defect=False):
        path = write_part(self.folder / part / f"{name}.png", seed, defect)
        self.images.ingest(self.pid, [Candidate(path, path.name, part)], lambda *_: None, lambda: False)
        return next(i for i, record in self.images.load(self.pid).items() if record.name == path.name)

    def label(self, image_id, class_id):
        self.labels.set_class(self.pid, image_id, class_id, 0, annotation_type=TYPE)

    def reference(self, image_id, class_id):
        self.labels.import_reference(self.pid, image_id, class_id, "measure_some", annotation_type=TYPE)

    def learn(self, **options):
        job = submit_learn(
            self.scheduler,
            self.images,
            self.labels,
            self.families,
            self.devices,
            self.components,
            self.pid,
            **options,
        )
        return self.scheduler.wait(job.id, timeout=60)


@pytest.fixture
def kit(tmp_path, fake_components):
    with Workspace.open(tmp_path / "ws") as workspace:
        made = AnomalyKit(workspace, fake_components, tmp_path / "src")
        yield made
        made.scheduler.shutdown()


def populate(kit, normal=10, defects=3, open_normal=4, open_defects=3, kept=4):
    """Normal views in parts of two, labelled defects, images nobody labelled and images kept to measure."""
    seed = 0
    made = {"normal": [], "defect": [], "open": [], "kept": []}
    for index in range(normal):
        seed += 1
        image_id = kit.add(f"n{index}", f"part{index // 2}", seed)
        kit.label(image_id, kit.normal)
        made["normal"].append(image_id)
    for index in range(defects):
        seed += 1
        image_id = kit.add(f"d{index}", f"dpart{index}", seed, defect=True)
        kit.label(image_id, kit.defect)
        made["defect"].append(image_id)
    for index in range(open_normal + open_defects):
        seed += 1
        made["open"].append(kit.add(f"o{index}", f"opart{index}", seed, defect=index >= open_normal))
    for index in range(kept):
        seed += 1
        broken = index % 2 == 1
        image_id = kit.add(f"k{index}", f"kpart{index}", seed, defect=broken)
        kit.reference(image_id, kit.defect if broken else kit.normal)
        made["kept"].append(image_id)
    return made


def test_learn_state_says_what_normal_images_are_missing(kit):
    state = learn_state(kit.images, kit.labels, kit.pid)
    assert (state.can_learn, state.reason, state.needed, state.unit) == (False, NEED_NORMAL, 1, "images")
    for index in range(3):
        kit.label(kit.add(f"n{index}", f"p{index}", index), kit.normal)
    state = learn_state(kit.images, kit.labels, kit.pid)
    assert (state.can_learn, state.reason, state.needed) == (
        True,
        NEED_NORMAL_FOR_SUGGESTIONS,
        MIN_NORMAL - 3,
    )
    for index in range(3, 5):
        kit.label(kit.add(f"n{index}", f"p{index}", index), kit.normal)
    state = learn_state(kit.images, kit.labels, kit.pid)
    assert (state.reason, state.needed, state.per_class[kit.normal], state.latest) == (None, None, 5, None)


def test_submit_refuses_without_a_normal_image_and_a_family_that_is_not_anomaly(kit):
    with pytest.raises(NotEnoughNormal):
        submit_learn(
            kit.scheduler, kit.images, kit.labels, kit.families, kit.devices, kit.components, kit.pid
        )
    with pytest.raises(FamilyNotTrainable):
        choose(kit.families, kit.devices, kit.components, "cls-memory-dinov2")


def test_a_family_that_works_from_prompts_needs_no_normal_image(kit):
    assert minimum_normal(Families().get("ano-winclip")) == 0
    assert minimum_normal(Families().get("ano-anomalydino")) == MIN_NORMAL_TO_LEARN
    state = learn_state(kit.images, kit.labels, kit.pid, minimum=0)
    assert state.can_learn and state.reason is None and state.min_classes == 0
    default = learn_state(kit.images, kit.labels, kit.pid)
    assert not default.can_learn and default.reason == NEED_NORMAL and default.needed == 1


def test_below_five_normal_images_the_bank_is_learned_but_nothing_is_suggested(kit, monkeypatch):
    monkeypatch.setattr(anomaly_learn, "WRITES_ORDER", True)
    made = populate(kit, normal=3, defects=1, kept=0)
    assert kit.learn().state == "done"
    card = list_cards(kit.project_dir, TYPE)[-1]
    assert card["levels"]["threshold"] is None and card["suggested"]["n"] == 0
    assert read_answers(kit.project_dir, card["number"]) == {}
    assert not kit.labels.get(kit.pid, made["open"][0], annotation_type=TYPE).suggestions
    order = read_order(kit.project_dir, card["number"])
    assert sorted(image_id for image_id, _ in order) == sorted(made["open"])
    assert {reason for _, reason in order} == {"variety"}  # no threshold: farthest first only


def test_a_learning_already_queued_is_followed_not_queued_twice(kit):
    populate(kit, kept=0)
    first = submit_learn(
        kit.scheduler,
        kit.images,
        kit.labels,
        kit.families,
        kit.devices,
        kit.components,
        kit.pid,
        params={"delay_ms": 200},
    )
    second = submit_learn(
        kit.scheduler,
        kit.images,
        kit.labels,
        kit.families,
        kit.devices,
        kit.components,
        kit.pid,
        params={"delay_ms": 200},
    )
    assert first.id == second.id
    kit.scheduler.cancel(first.id)
    ended = kit.scheduler.wait(first.id, timeout=60)
    assert ended.state in ("cancelled", "done")
    if ended.state == "cancelled":
        assert list_cards(kit.project_dir, TYPE) == []
        runs = list_runs(kit.project_dir, TYPE)
        assert (
            runs == [] or runs[0]["state"] == "cancelled"
        )  # a job cancelled while queued never starts a run


def reject(kit, image_id):
    record = kit.labels.get(kit.pid, image_id, annotation_type=TYPE)
    kit.labels.review(kit.pid, image_id, record.rev, [ReviewOp("s1", "reject")], annotation_type=TYPE)


def test_a_rejection_flips_the_side_of_its_image_only(kit):
    made = populate(kit)
    assert kit.learn().state == "done"
    abnormal, normal = made["open"][4], made["open"][0]
    reject(kit, abnormal)
    reject(kit, normal)
    assert kit.learn().state == "done"
    card = list_cards(kit.project_dir, TYPE)[-1]
    shown = {
        image_id: kit.labels.get(kit.pid, image_id, annotation_type=TYPE).suggestions[0]
        for image_id in made["open"]
    }
    assert (shown[abnormal]["class"], shown[abnormal]["level"]) == (kit.normal, "uncertain")
    assert (shown[normal]["class"], shown[normal]["level"]) == (kit.defect, "uncertain")
    assert shown[made["open"][5]]["class"] == kit.defect  # an image nobody rejected is still flagged
    assert card["rejections"] == 2
    levels = sum(card["suggested"][level] for level in ("likely", "uncertain", "dont_know"))
    assert levels == card["suggested"]["n"]


def test_rejections_never_change_the_measure(kit):
    made = populate(kit)
    assert kit.learn().state == "done"
    first = list_cards(kit.project_dir, TYPE)[-1]
    for image_id in made["open"]:
        reject(kit, image_id)
    assert kit.learn().state == "done"
    second = list_cards(kit.project_dir, TYPE)[-1]
    assert second["measure"] == first["measure"] and second["levels"] == first["levels"]
    assert read_reference_scores(kit.project_dir, second["number"]) == read_reference_scores(
        kit.project_dir, first["number"]
    )


def test_nearest_defects_uses_the_global_embeddings_of_the_worker():
    vectors = {
        name: np.asarray(row, dtype=np.float32)
        for name, row in {"a": [1.0, 0.0], "b": [0.0, 1.0], "x": [0.9, 0.1], "y": [0.1, 0.9]}.items()
    }
    found = anomaly_learn.nearest_defects(vectors, ["x", "y", "z"], {"a": "d1", "b": "d2"})
    assert found == {"x": "d1", "y": "d2"}
    assert anomaly_learn.nearest_defects(vectors, ["z"], {"a": "d1"}) == {}
    assert anomaly_scores.stack(vectors, []).shape == (0, 0)


def test_read_vectors_normalises_and_refuses_a_file_that_does_not_match(tmp_path):
    assert anomaly_learn.read_vectors(tmp_path, "v.npy", ["a"]) == {}
    np.save(tmp_path / "v.npy", np.asarray([[3.0, 4.0], [0.0, 0.0]], dtype=np.float16))
    found = anomaly_learn.read_vectors(tmp_path, "v.npy", ["a", "b"])
    assert np.allclose(found["a"], [0.6, 0.8]) and np.allclose(found["b"], [0.0, 0.0])
    assert anomaly_learn.read_vectors(tmp_path, "v.npy", ["a"]) == {}


def test_bank_ids_reads_the_ids_of_the_bank(tmp_path):
    assert anomaly_learn.bank_ids(tmp_path) == []
    np.savez(tmp_path / "bank.npz", tokens=np.zeros((2, 3)), ids=np.asarray(["n1", "n2"]))
    assert anomaly_learn.bank_ids(tmp_path) == ["n1", "n2"]
    np.savez(tmp_path / "bank.npz", tokens=np.zeros((2, 3)))
    assert anomaly_learn.bank_ids(tmp_path) == []


def test_order_of_leaves_out_images_without_an_embedding_and_gives_reasons():
    rng = np.random.default_rng(0)
    rows = rng.standard_normal((12, 4)).astype(np.float32)
    rows /= np.linalg.norm(rows, axis=1, keepdims=True)
    vectors = {f"i{index}": row for index, row in enumerate(rows)}
    candidates = [f"i{index}" for index in range(6, 12)] + ["no_vector"]
    scores = {image_id: 0.1 * index for index, image_id in enumerate(candidates)}
    levels = Levels(Threshold(0.3, 0.1, 6), 0.5, 0.05, {}, {}, None, None)
    guesses = {image_id: {"level": "uncertain"} for image_id in candidates}
    order = anomaly_learn.order_of(
        candidates, scores, guesses, levels, vectors, (["i0", "i1", "i2"], ["i3"]), {}, 1
    )
    assert sorted(image_id for image_id, _ in order) == sorted(candidates[:-1])
    assert {reason for _, reason in order} <= {"unsure", "variety", "looks_new"}
    assert anomaly_learn.order_of(["no_vector"], scores, {}, levels, vectors, ([], []), {}, 1) == []


def test_read_scores_without_the_files_is_empty(tmp_path):
    assert anomaly_learn.read_scores(tmp_path, "s.npy", "ids.json") == {}
    np.save(tmp_path / "s.npy", np.zeros(1))
    (tmp_path / "ids.json").write_text(json.dumps({"no": "list"}), encoding="utf-8")
    assert anomaly_learn.read_scores(tmp_path, "s.npy", "ids.json") == {}


def test_the_goal_chosen_last_sets_the_threshold_of_the_next_version(kit):
    populate(kit, kept=20)
    assert kit.learn().state == "done"
    first = list_cards(kit.project_dir, TYPE)[-1]
    assert first["threshold_level"] is None
    goal = {"goal": "false_alarms", "target": 0.0, "chosen_at": "2026-01-01T00:00:00Z"}
    write_choice(kit.project_dir, first["number"], goal)
    assert kit.learn().state == "done"
    second = list_cards(kit.project_dir, TYPE)[-1]
    assert second["threshold_level"] == {
        "goal": "false_alarms",
        "target": 0.0,
        "model": 1,
        "source": "target",
    }
    at = second["measure"]["at_threshold"]
    assert at["counted"] == "cross_fitted"  # each image counted by a threshold chosen without it
    assert at["normal_flagged"]["hits"] <= at["normal_flagged"]["n"] // 4
