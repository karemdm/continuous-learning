"""Shared fixtures and helpers of the tests in this folder."""

import json

import pytest

from continuous_learning.data.importing.classification.labeled_names import NEW
from continuous_learning.data.importing.classification.labeled_plan import ClassChoice
from continuous_learning.data.importing.detection.box_import import submit_import_boxes
from continuous_learning.data.importing.detection.box_plan import scan_boxes

WAIT = 20
SIZE = (100, 50)
DETECTION = "detection"


@pytest.fixture
def pid(stack):
    return stack[0].create("Tiles", types=["classification", "detection"]).id


def boxes_of(stack, pid, name):
    projects, images, labels, _, _ = stack
    (image_id,) = [key for key, record in images.load(pid).items() if record.name == f"{name}.jpg"]
    return labels.get(pid, image_id, annotation_type=DETECTION)


def run(stack, pid, scan, choices, replace=False, **options):
    _, images, labels, classes, scheduler = stack
    job = submit_import_boxes(
        scheduler, images, labels, classes, pid, scan, choices, replace, {"source": "boxes"}, **options
    )
    return scheduler.wait(job.id, WAIT)


@pytest.fixture
def yolo(tmp_path, make_image):
    """Six images: four with boxes, b with an empty file, d with a clamped, a flat and an outside box."""
    root = tmp_path / "set"
    for number, name in enumerate("abcdef", start=1):
        make_image(root / "images" / f"{name}.jpg", seed=number, size=SIZE)
    labels = root / "labels"
    labels.mkdir()
    lines = {
        "a": "0 0.2 0.2 0.2 0.2\n1 0.65 0.3 0.3 0.4\n",
        "b": "",
        "c": "0 0.5 0.5 0.4 0.4\n",
        "d": "0 0.95 0.9 0.3 0.4\n0 0.5 0.5 0.0 0.3\n0 1.5 0.5 0.2 0.2\n",
        "e": "1 0.5 0.5 0.4 0.4\n",
        "f": "1 0.3 0.3 0.2 0.2\n0 0.7 0.7 0.2 0.2\n",
    }
    for name, text in lines.items():
        (labels / f"{name}.txt").write_text(text, encoding="utf-8")
    (root / "classes.txt").write_text("Crack\nFree\n", encoding="utf-8")
    return root


def new_choices():
    return [ClassChoice("Crack", NEW), ClassChoice("Free", NEW)]


def coco_scan(tmp_path, make_image):
    for number, name in enumerate("abc", start=1):
        make_image(tmp_path / f"{name}.jpg", seed=number, size=SIZE)
    images = [{"id": number, "file_name": f"{name}.jpg"} for number, name in enumerate("abc", start=1)]
    annotations = [
        {"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 5, 20, 10]},
        {"id": 2, "image_id": 2, "category_id": 1, "bbox": [10, 5, 20, 10]},
        {"id": 3, "image_id": 2, "category_id": 1, "segmentation": [[1, 1, 5, 1, 5, 5]]},
    ]
    categories = [{"id": 1, "name": "Crack"}]
    (tmp_path / "coco.json").write_text(
        json.dumps({"images": images, "annotations": annotations, "categories": categories}), encoding="utf-8"
    )
    return scan_boxes(tmp_path / "coco.json", "coco")
