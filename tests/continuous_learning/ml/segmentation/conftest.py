"""Fixtures and helpers of the segmentation tests: a project with a fake worker and its versions."""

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
from continuous_learning.ml.segmentation.mask_matching import ImageMasks
from continuous_learning.projects.classes import Classes
from continuous_learning.projects.image_records import Candidate
from continuous_learning.projects.projects import Projects

WAIT = 60

FAST = Limits(heartbeat=20.0, cancel_grace=5.0, exit_grace=5.0, poll=0.02)

TRIANGLE = [[0.5, 0.5], [0.9, 0.5], [0.7, 0.9]]

SEGMENTATION = "segmentation"
SIZE = (10, 10)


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


def rect(x: int, y: int, w: int, h: int, size: tuple[int, int] = SIZE) -> np.ndarray:
    mask = np.zeros(size, dtype=bool)
    mask[y : y + h, x : x + w] = True
    return mask


def coco_ap50(images: list[ImageMasks], label: str, thresholds: tuple[float, ...] = (0.5,)) -> float:
    """The AP at IoU 0.5 (or the mean over ``thresholds``) of the COCO API (pycocotools) on the same masks."""
    mask_api = pytest.importorskip("pycocotools.mask")
    coco_module = pytest.importorskip("pycocotools.coco")
    cocoeval = pytest.importorskip("pycocotools.cocoeval")
    truth: dict[str, list[dict[str, object]]] = {"images": [], "annotations": [], "categories": [{"id": 1}]}
    results: list[dict[str, object]] = []
    for number, image in enumerate(images, start=1):
        truth["images"].append({"id": number, "height": SIZE[0], "width": SIZE[1]})
        for item in image.references:
            if item.label == label:
                rle = mask_api.encode(np.asfortranarray(item.mask.astype(np.uint8)))
                truth["annotations"].append(
                    {
                        "id": len(truth["annotations"]) + 1,
                        "image_id": number,
                        "category_id": 1,
                        "segmentation": {"size": list(SIZE), "counts": rle["counts"].decode()},
                        "area": int(item.mask.sum()),
                        "iscrowd": 0,
                    }
                )
        for item in image.predictions:
            if item.label == label:
                rle = mask_api.encode(np.asfortranarray(item.mask.astype(np.uint8)))
                results.append(
                    {
                        "image_id": number,
                        "category_id": 1,
                        "score": item.score,
                        "segmentation": {"size": list(SIZE), "counts": rle["counts"].decode()},
                    }
                )
    reference = coco_module.COCO()
    reference.dataset = truth
    reference.createIndex()
    if not results:
        return 0.0
    found = reference.loadRes(results)
    evaluator = cocoeval.COCOeval(reference, found, "segm")
    evaluator.params.iouThrs = np.array(thresholds)
    evaluator.params.areaRng = [[0.0, 1e10]]
    evaluator.params.areaRngLbl = ["all"]
    evaluator.evaluate()
    evaluator.accumulate()
    precision = evaluator.eval["precision"][:, :, 0, 0, 2]
    return float(np.mean(np.where(precision > -1, precision, 0.0)))
