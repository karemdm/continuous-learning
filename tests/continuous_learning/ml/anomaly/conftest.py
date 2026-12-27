"""Fixtures and helpers of the anomaly tests: a project of parts, the fake worker, a populated project."""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.classes.review import ReviewOp
from continuous_learning.labeling.classes.summaries import ClassImport
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.anomaly.learn import submit_learn
from continuous_learning.ml.anomaly.learn_state import normal_class
from continuous_learning.ml.catalog.families import Families
from continuous_learning.ml.envs.devices import DeviceProbe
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


def reject(kit, image_id):
    record = kit.labels.get(kit.pid, image_id, annotation_type=TYPE)
    kit.labels.review(kit.pid, image_id, record.rev, [ReviewOp("s1", "reject")], annotation_type=TYPE)
