"""Tests of segmentation.predict."""

import sys
from pathlib import Path

import numpy as np
import pytest
from tests.conftest import answer_of

from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.classes.summaries import ObjectImport
from continuous_learning.labeling.labels import Labels
from continuous_learning.labeling.shapes.shapes import MASK, POLYGON, ShapeInput
from continuous_learning.ml.catalog.families import Families
from continuous_learning.ml.core.runner import Limits
from continuous_learning.ml.envs.devices import DeviceProbe
from continuous_learning.ml.segmentation import predict as segment_predict
from continuous_learning.ml.segmentation import segment
from continuous_learning.ml.versions.versions import write_current
from continuous_learning.projects.classes import Classes
from continuous_learning.projects.image_records import Candidate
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


def test_a_prediction_after_another_version_became_current_writes_nothing(kit, monkeypatch):
    kit.populate(teach=6, unlabelled=2)
    kit.scheduler.wait(kit.train().id, WAIT)
    write_current(kit.project_dir, SEGMENTATION, 1)
    monkeypatch.setattr(segment_predict, "writes_suggestions", lambda *_: False)
    done = kit.scheduler.wait(kit.predict().id, WAIT)
    assert done.result["suggested"] == 0 and done.result["current"] is False


def test_two_predictions_asked_at_once_queue_one_job_that_both_follow(kit, at_once):
    kit.populate(teach=6, unlabelled=2)
    kit.scheduler.wait(kit.train().id, WAIT)
    write_current(kit.project_dir, SEGMENTATION, 1)
    with kit.scheduler.hold():
        jobs = at_once(kit.scheduler, kit.predict)
    assert len(jobs) == 2 and jobs[0].id == jobs[1].id
    assert [job.kind for job in kit.scheduler.list(kit.pid)].count(segment_predict.PREDICT) == 1
    kit.scheduler.wait(jobs[0].id, WAIT)
