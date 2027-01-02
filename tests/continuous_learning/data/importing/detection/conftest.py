"""Shared fixtures and helpers of the tests in this folder."""

import json

import pytest

from continuous_learning.core.storage import write_json
from continuous_learning.data.importing import jobs
from continuous_learning.data.importing.classification.labeled_names import NEW
from continuous_learning.data.importing.classification.labeled_plan import ClassChoice
from continuous_learning.data.importing.detection.box_import import submit_import_boxes
from continuous_learning.data.importing.detection.box_plan import scan_boxes
from continuous_learning.data.media.image_collect import check_folder
from continuous_learning.labeling.boxes.boxes import BoxInput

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


VIDEO = "cd" * 8
FRAME_SIZE = (96, 48)


@pytest.fixture
def clip(stack, tmp_path, make_image):
    """A detection project with four frames of the video ``clip.mp4`` (a fifth image is no frame), class car.

    Frame 0 and 2 hold keyframes of track 1 (frame 1 gets a held box by interpolation), frame 3 a car with no
    track. Returns the project id and the frame ids in the order of the video.
    """
    projects, images, labels, classes, scheduler = stack
    project_id = projects.create("Clip", types=["detection"]).id
    classes.add(project_id, "car", annotation_type=DETECTION)
    folder = tmp_path / "frames"
    for number in range(5):
        make_image(folder / f"f{number}.jpg", seed=number + 1, size=FRAME_SIZE)
    job = jobs.submit_import_folder(scheduler, images, project_id, check_folder(str(folder)))
    assert scheduler.wait(job.id, WAIT).state == "done"
    path = projects.path_of(project_id) / "images.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    order = sorted(data["images"], key=lambda key: data["images"][key]["name"])
    for number, key in enumerate(order[:4]):
        data["images"][key].update({"video": VIDEO, "frame": number * 10, "time": number / 4})
    write_json(path, data)
    write_json(
        projects.path_of(project_id) / "videos" / f"{VIDEO}.json",
        {"format_version": 1, "id": VIDEO, "name": "clip.mp4", "fps": 25.0, "frames": 40},
    )
    frames = order[:4]
    labels.set_boxes(project_id, frames[0], [BoxInput(None, "c001", [0.1, 0.1, 0.25, 0.25], track=1)], 0)
    labels.set_boxes(project_id, frames[2], [BoxInput(None, "c001", [0.5, 0.1, 0.25, 0.25], track=1)], 0)
    labels.set_boxes(project_id, frames[3], [BoxInput(None, "c001", [0.5, 0.5, 0.25, 0.25])], 0)
    labels.interpolate_track(project_id, VIDEO, 1)
    return project_id, frames


def write_mot(root, name="clip", frames=4, lines=None, labels="car\nbus\n"):
    """Write a MOT sequence: the ``seqinfo.ini``, the ``gt.txt`` and the names of the classes."""
    (root / "gt").mkdir(parents=True, exist_ok=True)
    (root / "seqinfo.ini").write_text(
        f"[Sequence]\nname={name}\nseqLength={frames}\nimWidth=96\nimHeight=48\n", encoding="utf-8"
    )
    default = ["1,1,0,0,24,12,1,1,1", "2,1,12,0,24,12,0,1,1", "3,-1,48,24,24,12,1,2,1"]
    (root / "gt" / "gt.txt").write_text("\n".join(lines or default) + "\n", encoding="utf-8")
    (root / "gt" / "labels.txt").write_text(labels, encoding="utf-8")
    return root
