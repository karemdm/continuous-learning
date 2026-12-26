"""Tests of anomaly.scores."""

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
from continuous_learning.labeling.classes.review import ReviewOp
from continuous_learning.labeling.classes.summaries import ClassImport
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.anomaly.anomaly import Levels, Threshold
from continuous_learning.ml.anomaly.learn import submit_learn
from continuous_learning.ml.anomaly.learn_state import normal_class
from continuous_learning.ml.anomaly.scores import (
    bank_ids,
    defect_class_of,
    guess_of,
    keep_maps,
    kept_ids,
    measure_anomaly,
    measure_kept,
    share,
)
from continuous_learning.ml.catalog.families import Families
from continuous_learning.ml.envs.devices import DeviceProbe
from continuous_learning.ml.versions.models import list_cards, version_dir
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


def test_share_gives_a_wilson_interval_around_the_share():
    found = share(8, 10)
    assert found["value"] == 0.8 and found["low"] < 0.8 < found["high"] and found["n"] == 10
    assert share(0, 0)["value"] is None
    none, every = share(0, 14), share(14, 14)
    assert str(none["low"]) == "0.0" and str(every["high"]) == "1.0"  # never -0.0 nor past 1


def test_measure_anomaly_adds_the_shares_at_the_threshold():
    scores = [0.1] * 10 + [0.9] * 9 + [0.05]
    abnormal = [False] * 10 + [True] * 10
    measured = measure_anomaly(scores, abnormal, [str(index) for index in range(20)], 0.5)
    shares = measured["at_threshold"]
    assert (shares["defects_found"]["hits"], shares["defects_found"]["n"]) == (9, 10)
    assert shares["normal_flagged"]["hits"] == 0
    assert "at_threshold" not in measure_anomaly(scores, abnormal, ["g"] * 20, None)
    assert "at_threshold" not in measure_anomaly(scores[:5], abnormal[:5], ["g"] * 5, 0.5)


def levels_for(likely_abnormal=0.8, likely_normal=0.2):
    return Levels(Threshold(0.5, 0.3, 10), likely_abnormal, likely_normal, {}, {}, None, None)


def test_guess_of_gives_the_side_the_level_and_the_other_side_to_fall_back_on():
    abnormal = guess_of(0.9, levels_for(), "n", ("d", True), 2, "j1")
    assert (abnormal["class"], abnormal["level"], abnormal["model"]) == ("d", "likely", 2)
    assert [item["class"] for item in abnormal["top"]] == ["d", "n"]
    assert guess_of(0.9, levels_for(), "n", ("d", False), 2, "j1")["level"] == "uncertain"
    normal = guess_of(0.1, levels_for(), "n", ("d", True), 2, "j1")
    assert (normal["class"], normal["level"]) == ("n", "likely")
    assert [item["class"] for item in normal["top"]] == ["n", "d"]
    assert guess_of(0.4, levels_for(), "n", ("d", True), 2, "j1")["level"] == "uncertain"


def test_defect_class_of_one_class_several_and_nearest():
    assert defect_class_of("i", ["d1"], {}) == ("d1", True)
    assert defect_class_of("i", ["d1", "d2"], {}) == ("d1", False)
    assert defect_class_of("i", ["d1", "d2"], {"i": "d2"}) == ("d2", False)


def reject(kit, image_id):
    record = kit.labels.get(kit.pid, image_id, annotation_type=TYPE)
    kit.labels.review(kit.pid, image_id, record.rev, [ReviewOp("s1", "reject")], annotation_type=TYPE)


def test_a_rejection_never_enters_the_bank(kit):
    made = populate(kit)
    assert kit.learn().state == "done"
    first = list_cards(kit.project_dir, TYPE)[-1]
    for image_id in made["open"]:
        reject(kit, image_id)
    assert kit.learn().state == "done"
    second = list_cards(kit.project_dir, TYPE)[-1]
    assert second["support"] == first["support"] and second["bank"] == first["bank"]
    banked = bank_ids(version_dir(kit.project_dir, second["number"]))
    assert sorted(banked) == sorted(made["normal"])  # only the images a person labelled Normal


def kept_entry(reference):
    return SimpleNamespace(in_evaluation=True, reference=reference)


def test_kept_ids_lists_the_scored_images_kept_to_measure_in_the_order_to_do():
    entries = {"a": kept_entry("n"), "b": None, "c": kept_entry("d"), "d": kept_entry("n")}
    assert kept_ids(entries, ["d", "b", "c", "a"], {"a": 0.1, "b": 0.2, "d": 0.3}) == ["d", "a"]


def test_measure_kept_counts_the_images_kept_to_measure_the_worker_could_not_read():
    entries = {f"n{i}": kept_entry("normal") for i in range(4)} | {f"d{i}": kept_entry("x") for i in range(4)}
    scores = {f"n{i}": 0.1 * i for i in range(4)} | {f"d{i}": 0.9 for i in range(3)}
    ids = kept_ids(entries, list(entries), scores)
    measured = measure_kept(entries, ids, scores, "normal", {}, 0.5)
    assert measured["without_score"] == 1


def test_keep_maps_copies_only_the_maps_of_the_images_given(tmp_path):
    out, target = tmp_path / "out", tmp_path / "version"
    (out / "anomaly").mkdir(parents=True)
    target.mkdir()
    for image_id in ("a", "b"):
        (out / "anomaly" / f"{image_id}.npy").write_bytes(b"x")
    keep_maps(out, target, ["a", "missing"])
    assert sorted(path.name for path in (target / "maps").iterdir()) == ["a.npy"]
