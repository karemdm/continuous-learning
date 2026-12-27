"""Fixtures and helpers of the export tests: imports, exports, and a YOLO folder with random boxes."""

import random
from pathlib import Path

import pytest
from PIL import Image

from continuous_learning.data.export.dataset_export import submit_export
from continuous_learning.data.export.plan import ExportOptions
from continuous_learning.data.export.upright import ORIENTATION_TAG
from continuous_learning.data.importing import jobs
from continuous_learning.data.importing.classification.labeled_folder import ROOT, scan_folder
from continuous_learning.data.importing.classification.labeled_import import submit_import_labeled
from continuous_learning.data.importing.classification.labeled_names import NEW
from continuous_learning.data.importing.classification.labeled_plan import ClassChoice
from continuous_learning.data.importing.detection.box_import import submit_import_boxes
from continuous_learning.data.importing.detection.box_plan import scan_boxes
from continuous_learning.data.media.image_collect import check_folder
from continuous_learning.projects.image_records import ImageRecord
from continuous_learning.projects.tasks import Tasks

WAIT = 20

BOX_SIZE = (97, 53)  # odd sizes, so the pixel coordinates are never round numbers

NAMES = ["Crack", "Free", "Blow"]


def relative_boxes(seed):
    """Boxes with six decimals, as the label store keeps them (``[x, y, w, h]``)."""
    rng = random.Random(seed)
    return [
        (
            rng.randrange(3),
            tuple(round(rng.uniform(0.0, 0.7), 6) for _ in range(2))
            + tuple(round(rng.uniform(0.06, 0.25), 6) for _ in range(2)),
        )
        for _ in range(rng.randrange(1, 4))
    ]


def build_yolo(root, make_image, count=6, unlabeled=False):
    """A YOLO folder: ``count`` images with random boxes, one with an empty label file.

    With ``unlabeled`` it also has an image with no label file, which an import leaves out.
    """
    expected = {}
    for number in range(count):
        name = f"img{number}"
        make_image(root / "images" / f"{name}.jpg", seed=number + 1, size=BOX_SIZE)
        boxes = [] if number == 1 else relative_boxes(number)
        lines = [f"{c} {x + w / 2:.7f} {y + h / 2:.7f} {w:.6f} {h:.6f}" for c, (x, y, w, h) in boxes]
        (root / "labels").mkdir(exist_ok=True)
        (root / "labels" / f"{name}.txt").write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")
        expected[f"{name}.jpg"] = sorted((NAMES[c], tuple(box)) for c, box in boxes)
    if unlabeled:
        make_image(root / "images" / "nolabel.jpg", seed=99, size=BOX_SIZE)
    (root / "classes.txt").write_text("".join(f"{name}\n" for name in NAMES), encoding="utf-8")
    return expected


def record(name, extension=".jpg", image_id="0123456789abcdef"):
    return ImageRecord(image_id, name, (), extension, "x", 1, 1, 1, "2026", "g")


def import_dataset(stack, project_name, root, anchor, level, mapping, masks=True):
    """Import class folders into a new project; ``mapping`` is folder name -> class name."""
    projects, images, labels, classes, scheduler = stack
    project = projects.create(project_name)
    found = scan_folder(check_folder(str(root)), anchor, level)
    choices = [ClassChoice(name, NEW, new_name=target) for name, target in mapping.items()]
    job = submit_import_labeled(
        scheduler, images, labels, classes, project.id, found.scan, choices, False, masks, {}
    )
    assert scheduler.wait(job.id, WAIT).state == "done"
    return project.id


@pytest.fixture
def source(stack, tmp_path, dataset):
    """A project with 3 Crack, 2 Free (with masks) and 1 image without a class."""
    root = dataset.build(tmp_path / "src", {"Crack": 3, "Free": 2}, masks=True)
    pid = import_dataset(stack, "Tiles", root, ROOT, 1, {"Crack": "Trinca", "Free": "Sem defeito"})
    extra = tmp_path / "extra"
    dataset.build(extra, {"loose": 1})
    found = scan_folder(check_folder(str(extra)), ROOT, 1)
    projects, images, labels, classes, scheduler = stack
    images.ingest(pid, found.scan.candidates)
    return pid


def export(stack, pid, folder, **options):
    projects, images, labels, classes, scheduler = stack
    job = submit_export(scheduler, images, labels, pid, folder, ExportOptions(**options))
    return scheduler.wait(job.id, WAIT)


@pytest.fixture
def two_tasks(stack, tmp_path, dataset):
    """A project with Task 1 (3 images, jobs of 2) and "Field" (2 images), and one label in each."""
    projects, images, labels, classes, scheduler = stack
    tasks = Tasks(projects, images)
    pid = projects.create("Tiles").id
    classes.add(pid, "Crack")
    for name, count, size in (("one", 3, 2), ("two", 2, None)):
        folder = dataset.build(tmp_path / name, {"x": count})
        target = tasks.target(pid, "Field" if name == "two" else None, size)
        job = jobs.submit_import_folder(scheduler, images, pid, check_folder(str(folder)), target=target)
        assert scheduler.wait(job.id, WAIT).state == "done"
    first, second = tasks.load(pid)
    labels.set_class(pid, first.images[0], "c001", 0)
    labels.set_class(pid, second.images[1], "c001", 0)
    return pid, tasks, first, second


def new_project(stack, name):
    projects, _, _, classes, _ = stack
    return projects.create(name, types=["detection"]).id


def import_boxes(stack, pid, path, annotation_format, **options):
    projects, images, labels, classes, scheduler = stack
    files = {"coco": "annotations.json", "cvat": "annotations.xml"}
    source = Path(path) / files[annotation_format] if annotation_format in files else Path(path)
    scan = scan_boxes(source, annotation_format)
    choices = [ClassChoice(name, NEW) for name in {box.name for item in scan.images for box in item.boxes}]
    job = submit_import_boxes(
        scheduler, images, labels, classes, pid, scan, choices, False, {}, purpose="teach_all", **options
    )
    assert scheduler.wait(job.id, WAIT).state == "done"


def files_of(root):
    return {
        path.relative_to(root).as_posix(): path.read_bytes() for path in root.rglob("*") if path.is_file()
    }


def turned_picture(path, orientation, kind="JPEG", size=(200, 100)):
    """Write a picture whose pixels are ``size`` with an EXIF orientation tag, and return the path."""
    image = Image.new("RGB", size, (10, 20, 30))
    image.paste((250, 0, 0), (0, 0, 20, 10))  # a red corner at the top left of the raw pixels
    exif = Image.Exif()
    exif[ORIENTATION_TAG] = orientation
    image.save(path, format=kind, exif=exif.tobytes())
    return path
