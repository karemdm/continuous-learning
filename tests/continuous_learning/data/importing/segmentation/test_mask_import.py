import numpy as np
import pytest
from PIL import Image

from continuous_learning.core.errors_labels import InvalidRequest
from continuous_learning.core.errors_projects import ClassNotFound, TypeNotAvailable
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.storage import write_json
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.formats.shape_scan import mask_values
from continuous_learning.data.importing.segmentation.mask_import import (
    parts,
    shapes_of,
    submit_label_masks,
    values_found,
)
from continuous_learning.data.media.image_records import ImageRecord, MaskRef
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.labels import Labels
from continuous_learning.labeling.shapes.shapes import MASK
from continuous_learning.projects.classes import Classes
from continuous_learning.projects.projects import Projects

WAIT = 20
SEGMENTATION = "segmentation"
WIDTH, HEIGHT = 40, 30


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


def two_blocks(value_a=1, value_b=2):
    """Two separate blocks of value_a and one block of value_b on background 0."""
    pixels = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    pixels[2:8, 2:10] = value_a
    pixels[20:28, 2:10] = value_a
    pixels[10:20, 20:35] = value_b
    return pixels


@pytest.fixture
def masked(stack):
    """A segmentation project (Cell, Dust) and four images; three have a paired mask, one is unreadable."""
    projects, images, _, classes, _ = stack
    project = projects.create("Cells", types=[SEGMENTATION])
    classes.add(project.id, "Cell", annotation_type=SEGMENTATION)
    classes.add(project.id, "Dust", annotation_type=SEGMENTATION)
    records = {}
    for number in range(1, 5):
        image_id = f"{number:016x}"
        mask_id = f"{number:02d}" + "ab" * 7
        path = images.mask_path(mask_id, ".png")
        path.parent.mkdir(parents=True, exist_ok=True)
        if number == 4:
            path.write_bytes(b"not a png")
        else:
            Image.fromarray(two_blocks() if number < 3 else np.zeros((HEIGHT, WIDTH), np.uint8)).save(path)
        mask = (MaskRef(mask_id, ".png", f"{number}.png"),)
        records[image_id] = ImageRecord(
            image_id, f"{number}.jpg", (), ".jpg", "x", 10, WIDTH, HEIGHT, "2026-01-01", "g", mask
        )
    records["00000000000000ff"] = ImageRecord(
        "00000000000000ff", "plain.jpg", (), ".jpg", "x", 10, WIDTH, HEIGHT, "2026-01-01", "g"
    )
    data = {"format_version": 1, "images": {key: item.to_json() for key, item in records.items()}}
    write_json(projects.path_of(project.id) / "images.json", data)
    return project.id, sorted(records)


def test_mask_values_read_grey_palette_and_colour(tmp_path):
    grey = tmp_path / "grey.png"
    Image.fromarray(two_blocks(255, 128)).save(grey)
    assert set(np.unique(mask_values(grey))) == {0, 128, 255}
    colour = tmp_path / "colour.png"
    rgb = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    rgb[0:5, 0:5] = (255, 0, 0)
    Image.fromarray(rgb).save(colour)
    assert set(np.unique(mask_values(colour))) == {0, 255 << 16}


def test_parts_split_a_mask_and_keep_its_holes():
    mask = two_blocks() == 1
    mask[22:26, 4:8] = False  # a hole in the lower block
    found = parts(mask)
    assert len(found) == 2 and np.array_equal(found[0] | found[1], mask)
    assert not found[0][23, 5] and not found[1][23, 5]


def test_shapes_of_give_one_object_per_part_of_each_class():
    values = two_blocks()
    instances = shapes_of(values, {1: "c001", 2: "c002", 9: "c002"})
    assert [(item.class_id, item.kind) for item in instances] == [
        ("c001", MASK),
        ("c001", MASK),
        ("c002", MASK),
    ]
    joined = shapes_of(values, {1: "c001", 2: "c001"})
    assert {item.class_id for item in joined} == {"c001"}
    assert sum(int(item.mask.sum()) for item in joined if item.mask is not None) == 48 + 64 + 150
    assert shapes_of(values, {7: "c001"}) == []


def test_values_found_counts_the_images_of_each_value(stack, masked):
    _, images, *_ = stack
    pid, _ = masked
    assert values_found(images, pid) == {0: 3, 1: 2, 2: 2}


def test_the_job_teaches_some_images_and_keeps_the_rest_to_measure(stack, masked):
    projects, images, labels, _, scheduler = stack
    pid, ids = masked
    job = submit_label_masks(
        scheduler,
        images,
        labels,
        pid,
        SEGMENTATION,
        {1: "c001", 2: "c002"},
        "teach_some",
        per_class=1,
        seed=3,
    )
    done = scheduler.wait(job.id, WAIT)
    assert done.state == "done"
    counts = done.result["labels"]
    assert (counts["taught"], counts["reference"], counts["unreadable"]) == (2, 1, 1)
    assert counts["set"] == 3 and done.params["source"] == "masks"
    states = {iid: labels.get(pid, iid, annotation_type=SEGMENTATION) for iid in ids[:3]}
    taught = [label for label in states.values() if label.objects]
    assert len(taught) == 1 and len(taught[0].objects) == 3 and taught[0].complete
    empty = [label for label in states.values() if not label.objects and label.complete]
    assert len(empty) == 1  # a mask with only background: No object
    assert labels.summary(pid, annotation_type=SEGMENTATION).reference.total == 1
    again = scheduler.wait(
        submit_label_masks(
            scheduler,
            images,
            labels,
            pid,
            SEGMENTATION,
            {1: "c001", 2: "c002"},
            "teach_some",
            per_class=1,
            seed=3,
        ).id,
        WAIT,
    )
    assert again.result["labels"]["same"] == 3


def test_the_job_can_teach_all_or_measure_all(stack, masked):
    _, images, labels, _, scheduler = stack
    pid, ids = masked
    job = submit_label_masks(
        scheduler, images, labels, pid, SEGMENTATION, {1: "c001", 2: "c002"}, "measure_all"
    )
    counts = scheduler.wait(job.id, WAIT).result["labels"]
    assert (counts["taught"], counts["reference"], counts["reference_objects"]) == (0, 3, 6)
    assert all(labels.get(pid, iid, annotation_type=SEGMENTATION).objects == () for iid in ids)
    job = submit_label_masks(scheduler, images, labels, pid, SEGMENTATION, {1: "c001"}, "teach_all")
    counts = scheduler.wait(job.id, WAIT).result["labels"]
    assert (counts["taught"], counts["objects"]) == (3, 4)


def test_a_bad_choice_is_refused_before_the_job(stack, masked):
    projects, images, labels, _, scheduler = stack
    pid, _ = masked
    with pytest.raises(InvalidRequest):
        submit_label_masks(scheduler, images, labels, pid, SEGMENTATION, {})
    with pytest.raises(InvalidRequest):
        submit_label_masks(scheduler, images, labels, pid, SEGMENTATION, {1: "c001"}, "teach_most")
    with pytest.raises(InvalidRequest):
        submit_label_masks(scheduler, images, labels, pid, SEGMENTATION, {1: "c001"}, per_class=0)
    with pytest.raises(ClassNotFound):
        submit_label_masks(scheduler, images, labels, pid, SEGMENTATION, {1: "c003"})
    other = projects.create("Boxes", types=["detection"]).id
    with pytest.raises(TypeNotAvailable):
        submit_label_masks(scheduler, images, labels, other, "detection", {1: "c001"})
