"""Tests of export.training_masks (through the training set export, with real files)."""

import json

import numpy as np
import pytest
from PIL import Image

from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.export.split import TEST, SplitOptions
from continuous_learning.data.export.training_masks import MASK_OUTPUTS
from continuous_learning.data.export.training_set import plan_training_set, submit_training_export
from continuous_learning.data.importing.classification.labeled_names import NEW
from continuous_learning.data.importing.classification.labeled_plan import ClassChoice
from continuous_learning.data.importing.segmentation.shape_import import submit_import_shapes
from continuous_learning.data.importing.segmentation.shape_plan import scan_shapes
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.labels import Labels
from continuous_learning.projects.classes import Classes
from continuous_learning.projects.projects import Projects

WAIT = 30
SEGMENTATION = "segmentation"
WIDTH, HEIGHT = 60, 40
PLACES = {"A": (2, 2, 18, 18), "B": (32, 12, 52, 34)}
COUNT = 12


@pytest.fixture
def stack(tmp_path):
    with Workspace.open(tmp_path / "ws") as workspace:
        projects = Projects(workspace)
        images = Images(projects)
        labels = Labels(projects, images)
        classes = Classes(projects, labels.count_class)
        scheduler = Scheduler(workspace)
        scheduler.start()
        yield projects, images, labels, classes, scheduler
        scheduler.shutdown()


def corners(x0, y0, x1, y1):
    return [x0, y0, x1, y0, x1, y1, x0, y1]


def kinds(number):
    """The classes drawn on image ``number``: A on the even ones, B on the odd ones, both on every third."""
    return ("A", "B") if number % 3 == 0 else (("A",) if number % 2 == 0 else ("B",))


def import_cells(stack, tmp_path, make_image, **options):
    """A segmentation project imported from COCO polygons: one rectangle per class drawn."""
    projects, images, labels, classes, scheduler = stack
    root = tmp_path / "set"
    listed, annotations = [], []
    for number in range(1, COUNT + 1):
        make_image(root / "images" / f"i{number:02d}.jpg", seed=number, size=(WIDTH, HEIGHT))
        listed.append({"id": number, "file_name": f"i{number:02d}.jpg"})
        for name in kinds(number):
            segmentation = [corners(*PLACES[name])]
            annotations.append(
                {"id": len(annotations) + 1, "image_id": number, "category_id": "AB".index(name) + 1,
                 "segmentation": segmentation}
            )  # fmt: skip
    categories = [{"id": 1, "name": "A"}, {"id": 2, "name": "B"}]
    source = root / "ann.json"
    source.write_text(json.dumps({"images": listed, "annotations": annotations, "categories": categories}))
    pid = projects.create("Cells", types=[SEGMENTATION]).id
    choices = [ClassChoice("A", NEW), ClassChoice("B", NEW)]
    scan = scan_shapes(source, "coco")
    job = submit_import_shapes(
        scheduler, images, labels, classes, pid, scan, choices, False, {}, SEGMENTATION, **options
    )
    assert scheduler.wait(job.id, WAIT).state == "done"
    return pid


def export(stack, pid, out, output, options):
    _, images, labels, _, scheduler = stack
    job = submit_training_export(scheduler, images, labels, pid, out, SEGMENTATION, options, "", output)
    done = scheduler.wait(job.id, WAIT)
    assert done.state == "done", (done.error_code, done.error_params)
    return done.result


def read_png(path):
    return np.array(Image.open(path))


def inside(place):
    x0, y0, x1, y1 = place
    return (y0 + y1) // 2, (x0 + x1) // 2


def test_semantic_masks_read_back_with_the_class_of_each_pixel(stack, tmp_path, make_image):
    pid = import_cells(stack, tmp_path, make_image, purpose="teach_all")
    out = tmp_path / "out"
    result = export(stack, pid, out, "semantic", SplitOptions(seed=2))
    assert result["counts"]["images"] == COUNT
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["layout"] == "masks" and manifest["output"] == "semantic"
    assert [entry["name"] for entry in manifest["classes"]] == ["A", "B"]
    seen = 0
    for part in ("train", "val", "test"):
        if not (out / part).exists():
            continue
        assert (out / part / "classes.txt").read_text(encoding="utf-8") == "background\nA\nB\n"
        for image in (out / part / "images").iterdir():
            pixels = read_png(out / part / "masks" / f"{image.stem}.png")
            assert pixels.shape == (HEIGHT, WIDTH) and set(np.unique(pixels)) <= {0, 1, 2}
            drawn = kinds(int(image.stem[1:]))
            for value, name in enumerate("AB", start=1):
                assert (pixels[inside(PLACES[name])] == value) == (name in drawn)
            assert pixels[HEIGHT - 1, 0] == 0
            seen += 1
    assert seen == COUNT
    total = sum(sum(entry["shapes"].values()) for entry in manifest["classes"])
    assert total == sum(len(kinds(number)) for number in range(1, COUNT + 1))


def test_instance_masks_name_the_class_of_each_object_and_repeat_byte_for_byte(stack, tmp_path, make_image):
    pid = import_cells(stack, tmp_path, make_image, purpose="teach_all")
    export(stack, pid, tmp_path / "one", "instance", SplitOptions(seed=4))
    export(stack, pid, tmp_path / "two", "instance", SplitOptions(seed=4))
    files = {p.relative_to(tmp_path / "one").as_posix(): p.read_bytes() for p in (tmp_path / "one").rglob("*")
             if p.is_file()}  # fmt: skip
    again = {p.relative_to(tmp_path / "two").as_posix(): p.read_bytes() for p in (tmp_path / "two").rglob("*")
             if p.is_file()}  # fmt: skip
    assert files == again
    train = tmp_path / "one" / "train"
    tables = json.loads((train / "instances.json").read_text(encoding="utf-8"))
    for name, objects in tables.items():
        pixels = read_png(train / name)
        assert set(np.unique(pixels)) - {0} == {entry["id"] for entry in objects}
        assert sorted(entry["class"] for entry in objects) == sorted(kinds(int(name.rsplit("/", 1)[-1][1:3])))


def test_the_images_kept_to_measure_leave_with_their_masks_in_test(stack, tmp_path, make_image):
    pid = import_cells(stack, tmp_path, make_image, purpose="teach_some", per_class=4, seed=1)
    left = plan_training_set(stack[1], stack[2], pid, SEGMENTATION, SplitOptions(seed=1))
    assert sum(len(ids) for ids in left.parts.values()) < COUNT  # some images are kept to measure
    out = tmp_path / "out"
    export(stack, pid, out, "semantic", SplitOptions(seed=1, measure=True))
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert sum(part["images"] for part in manifest["parts"].values()) == COUNT
    for image in (out / TEST / "images").iterdir():
        pixels = read_png(out / TEST / "masks" / f"{image.stem}.png")
        assert set(np.unique(pixels)) - {0}  # every image has an object, kept to measure or not


def test_the_outputs_are_the_class_of_each_pixel_or_each_object():
    assert MASK_OUTPUTS == ("semantic", "instance")
