"""Tests of anomaly.parts."""

import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.classes.summaries import ClassImport
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.anomaly.compare_anomaly import read_reference_scores
from continuous_learning.ml.anomaly.learn import submit_learn
from continuous_learning.ml.anomaly.learn_state import normal_class
from continuous_learning.ml.anomaly.parts import (
    BY_IMAGE,
    BY_NEAR_DUPLICATE,
    BY_PART,
    folders_are_parts,
    leave_out_groups,
    measured_parts,
    part_groups,
    parts_were_used,
)
from continuous_learning.ml.anomaly.scores import (
    MAPS_FOLDER,
)
from continuous_learning.ml.catalog.families import Families
from continuous_learning.ml.core.runner import RUN_SCRIPT
from continuous_learning.ml.envs.devices import DeviceProbe
from continuous_learning.ml.versions.models import list_cards, version_dir, write_card
from continuous_learning.ml.versions.versions import list_runs, read_answers, read_order
from continuous_learning.projects.classes import Classes
from continuous_learning.projects.image_records import Candidate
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
        self.labels.import_references(
            self.pid, [ClassImport(image_id, class_id)], "measure_some", annotation_type=TYPE
        )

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


def test_folders_are_parts_when_the_normal_images_spread_over_many():
    assert folders_are_parts([f"kos{index // 8}" for index in range(80)])
    assert not folders_are_parts(["MT_Free"] * 80)
    assert not folders_are_parts(["a", "b", "c", "d"] * 3)  # fewer than MIN_NORMAL folders
    assert not folders_are_parts(["big"] * 10 + ["a", "b", "c", "d", "e"])  # one folder holds most


def test_leave_out_groups_join_the_part_and_its_near_duplicates():
    ids = [f"i{index}" for index in range(12)]
    folders = {image_id: f"part{index // 2}" for index, image_id in enumerate(ids)}
    near = {"i1": "i1", "i2": "i1"}  # a near-duplicate across two parts joins them
    groups, how = leave_out_groups(ids, folders, near)
    assert how == BY_PART
    assert groups["i0"] == groups["i1"] == groups["i2"] == groups["i3"] == "i0"
    assert groups["i4"] == groups["i5"] != groups["i0"]


def test_leave_out_groups_fall_back_to_near_duplicates_then_to_the_image():
    ids = ["a", "b", "c"]
    groups, how = leave_out_groups(ids, dict.fromkeys(ids, "MT_Free"), {"a": "a", "b": "a"})
    assert how == BY_NEAR_DUPLICATE and groups == {"a": "a", "b": "a", "c": "c"}
    groups, how = leave_out_groups(ids, {}, dict.fromkeys(ids, "a"))
    assert how == BY_IMAGE and groups == {"a": "a", "b": "b", "c": "c"}


def test_part_groups_resample_the_part_when_the_folders_are_parts_else_the_near_duplicates():
    ids = ["a", "b", "c", "d"]
    folders = {"a": "p1", "b": "p1", "c": "p2", "d": "p3"}
    near = {"c": "x", "d": "x"}
    assert part_groups(ids, folders, near, True) == {"a": "a", "b": "a", "c": "c", "d": "c"}
    assert part_groups(ids, folders, near, False) == {"a": "a", "b": "b", "c": "x", "d": "x"}


def test_parts_were_used_reads_the_rule_of_the_bank_from_the_cards(tmp_path):
    write_card(tmp_path, 1, {"type": ANOMALY, "bank": {"left_out": BY_NEAR_DUPLICATE}})
    write_card(tmp_path, 2, {"type": ANOMALY, "bank": {"left_out": BY_PART}})
    assert parts_were_used(tmp_path, ANOMALY, [1]) is False
    assert parts_were_used(tmp_path, ANOMALY, [1, 2]) is True


def test_measured_parts_groups_the_images_kept_to_measure_by_the_rule_of_the_versions(tmp_path):
    write_card(tmp_path, 1, {"type": ANOMALY, "bank": {"left_out": BY_NEAR_DUPLICATE}})
    write_card(tmp_path, 2, {"type": ANOMALY, "bank": {"left_out": BY_PART}})
    kept, taught = SimpleNamespace(in_evaluation=True), SimpleNamespace(in_evaluation=False)
    entries = {"a": kept, "b": kept, "c": taught, "d": None}
    records = {name: SimpleNamespace(group="p1") for name in "abcd"}
    assert measured_parts(tmp_path, ANOMALY, [1], entries, records, {}) == {"a": "a", "b": "b"}
    assert measured_parts(tmp_path, ANOMALY, [1, 2], entries, records, {}) == {"a": "a", "b": "a"}


def test_learn_writes_a_bank_version_with_its_run_suggestions_and_maps(kit):
    made = populate(kit)
    before = {
        image_id: kit.labels.get(kit.pid, image_id, annotation_type=TYPE) for image_id in made["normal"]
    }
    job = kit.learn()
    assert job.state == "done", job.error_code
    card = list_cards(kit.project_dir, TYPE)[-1]
    number = card["number"]
    assert (
        card["artefact"]["kind"] == "bank" and (version_dir(kit.project_dir, number) / "bank.npz").is_file()
    )
    assert card["bank"]["left_out"] == BY_PART and card["bank"]["groups"] == 5
    assert card["support"]["normal"] == 10 and card["support"]["defect"] == 3
    assert card["levels"]["threshold"] is not None and card["measure"]["n"] == 4
    answers = read_answers(kit.project_dir, number)
    assert set(answers) == set(made["open"])  # nothing for an image kept to measure or labelled
    maps = {path.stem for path in (version_dir(kit.project_dir, number) / MAPS_FOLDER).glob("*.npy")}
    assert maps == set(made["open"]) | set(made["defect"])  # never a bank Normal or a kept one
    for image_id in made["kept"]:
        assert not kit.labels.get(kit.pid, image_id, annotation_type=TYPE).suggestions
    flagged = [answers[image_id]["class"] for image_id in made["open"][4:]]
    assert flagged == [kit.defect] * 3
    assert read_order(kit.project_dir, number) is None  # the order did not save labels: none is kept
    kept_scores = read_reference_scores(kit.project_dir, number)
    assert set(kept_scores) == set(made["kept"])
    for image_id, record in before.items():
        after = kit.labels.get(kit.pid, image_id, annotation_type=TYPE)
        assert (after.class_label, after.rev) == (record.class_label, record.rev)
    runs = list_runs(kit.project_dir, TYPE)
    assert len(runs) == 1 and runs[0]["model"] == number and runs[0]["state"] == "done"
    assert runs[0]["kind"] == "memory" and runs[0]["step"] == "writing"


def real_fit(python, folder, items):
    """Run the fit of the real worker (random weights, 56 px, nothing downloaded) and read its scores."""
    spec = {
        "protocol": 1,
        "job": "j1",
        "op": "fit",
        "family": "ano-anomalydino",
        "family_version": 1,
        "worker": str(Path(RUN_SCRIPT).parent / "anomalydino.py"),
        "device": "cpu",
        "threads": 2,
        "seed": 0,
        "params": {"resolution": 56, "k": 1, "foreground_mask": "off"},
        "component": {"model": "vit_small_patch14_dinov2", "weights": None},
        "inputs": {"images": items},
        "out_dir": "out",
        "test": {"random_weights": True},
    }
    (folder / "fit.json").write_text(json.dumps(spec), encoding="utf-8")
    python_args = [python, "-u", str(RUN_SCRIPT), str(folder / "fit.json")]
    done = subprocess.run(python_args, cwd=folder, capture_output=True, text=True, timeout=900, check=False)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    ids = json.loads((folder / "out" / "normal_ids.json").read_text(encoding="utf-8"))
    return dict(zip(ids, np.load(folder / "out" / "normal_scores.npy").tolist(), strict=True))


@pytest.mark.ml
def test_the_real_worker_leaves_out_the_whole_part(tmp_path):
    python = os.environ.get("CONTINUOUS_LEARNING_ML_PYTHON") or sys.executable
    found = subprocess.run(
        [python, "-c", "import torch, timm"], capture_output=True, timeout=300, check=False
    )
    if found.returncode != 0:
        pytest.skip("the ML Python has no torch or timm")
    folders, items = {}, []
    for number in range(10):  # five parts, two views each: the second view is a copy of the first
        image_id, part = f"i{number}", f"p{number // 2}"
        path = tmp_path / f"{image_id}.png"
        pixels = np.random.default_rng(number // 2).integers(0, 255, (40, 40, 3), dtype=np.uint8)
        Image.fromarray(pixels).save(path)
        folders[image_id] = part
        items.append({"id": image_id, "path": str(path)})
    groups, how = leave_out_groups([item["id"] for item in items], folders, {})
    assert how == BY_PART
    by_image = real_fit(python, tmp_path, [{**item, "group": item["id"]} for item in items])
    (tmp_path / "out").rename(tmp_path / "by_image")
    by_part = real_fit(python, tmp_path, [{**item, "group": groups[item["id"]]} for item in items])
    assert max(by_image.values()) < 1e-3  # its twin stayed in the bank: every view looks perfectly normal
    assert min(by_part.values()) > 10 * max(by_image.values(), default=0.0)
