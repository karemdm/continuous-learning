"""Tests of segmentation.measuring."""

import sys
from pathlib import Path

import numpy as np
import pytest

from continuous_learning.core.errors_ml import (
    ModelNotFound,
)
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.media.image_records import Candidate
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.labels import Labels
from continuous_learning.labeling.shapes.shapes import MASK, POLYGON, ShapeInput
from continuous_learning.ml.catalog.families import Families
from continuous_learning.ml.core.runner import Limits
from continuous_learning.ml.envs.devices import DeviceProbe
from continuous_learning.ml.segmentation import measuring, segment
from continuous_learning.ml.segmentation import predict as segment_predict
from continuous_learning.ml.segmentation.measure import read_views
from continuous_learning.ml.versions.models import list_cards
from continuous_learning.ml.versions.versions import read_answers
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


def test_measuring_again_predicts_on_the_reference_it_has_now_and_keeps_the_card_as_it_was(kit):
    kit.populate(teach=6, unlabelled=1)
    held = kit.add_reference(12)
    kit.scheduler.wait(kit.train().id, WAIT)
    before = list_cards(kit.project_dir)[0]["measure"]
    for image_id in held[:3]:  # labelled since: they leave the reference
        kit.labels.set_shapes(kit.pid, image_id, kit.shapes(), 0, annotation_type=SEGMENTATION)
    answers = read_answers(kit.project_dir, 1)
    job = measuring.submit_measure(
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
    job = measuring.submit_measure(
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
        measuring.submit_measure(
            kit.scheduler, kit.images, kit.labels, kit.families, kit.devices, kit.pid, SEGMENTATION, 9, "cpu"
        )
