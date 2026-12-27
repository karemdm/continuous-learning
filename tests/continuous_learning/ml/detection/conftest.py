"""Fixtures and helpers of the detection tests: a project with a fake worker and its versions."""

import json
import sys
from pathlib import Path

import pytest
from tests.conftest import answer_of

from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.boxes.boxes import BoxInput
from continuous_learning.labeling.classes.constants import HUMAN
from continuous_learning.labeling.classes.summaries import ObjectImport
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.catalog.components import Components, variant_parts
from continuous_learning.ml.catalog.families import Families, resolve_params
from continuous_learning.ml.core.runner import Limits
from continuous_learning.ml.detection import detect
from continuous_learning.ml.envs.devices import DeviceProbe
from continuous_learning.ml.versions.models import version_dir, write_card
from continuous_learning.ml.versions.versions import write_current
from continuous_learning.projects.classes import Classes
from continuous_learning.projects.image_records import Candidate
from continuous_learning.projects.projects import Projects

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


def matching_choice(params=None):
    """The choice of a det-matching-ntt training on the CPU, without probing the ML Python."""
    family = Families().get("det-matching-ntt")
    variant = family.variants[0]
    values = resolve_params(family, params or {}, "cpu")
    return detect.DetectChoice(family, variant, "cpu", values, variant_parts(Components(), variant))
