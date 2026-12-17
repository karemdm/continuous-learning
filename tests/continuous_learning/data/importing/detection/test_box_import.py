"""Tests of detection.box_import."""

import json
import threading

import pytest

from continuous_learning.core.errors_labels import InvalidRequest
from continuous_learning.core.errors_projects import ClassNotFound, ImportInProgress, TypeNotAvailable
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.formats.box_scan import BoxScan, ImageBoxes, RawBox
from continuous_learning.data.importing.classification.labeled_names import EXISTING, NEW
from continuous_learning.data.importing.classification.labeled_plan import ClassChoice, resolve_choices
from continuous_learning.data.importing.detection.box_import import submit_import_boxes
from continuous_learning.data.importing.detection.box_plan import (
    build_box_preview,
    scan_boxes,
)
from continuous_learning.data.media.image_records import Candidate
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.labels import Labels
from continuous_learning.projects.classes import Classes
from continuous_learning.projects.projects import Projects

WAIT = 20


SIZE = (100, 50)


DETECTION = "detection"


@pytest.fixture
def stack(tmp_path):
    with Workspace.open(tmp_path / "ws") as workspace:
        projects = Projects(workspace)
        images = Images(projects)
        labels = Labels(projects, images)
        images.add_removal_listener(labels.discard)
        classes = Classes(projects, labels.count_class)
        scheduler = Scheduler(workspace)
        scheduler.start()
        yield projects, images, labels, classes, scheduler
        scheduler.shutdown()


@pytest.fixture
def pid(stack):
    return stack[0].create("Tiles", types=["classification", "detection"]).id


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


def run(stack, pid, scan, choices, replace=False, **options):
    _, images, labels, classes, scheduler = stack
    job = submit_import_boxes(
        scheduler, images, labels, classes, pid, scan, choices, replace, {"source": "boxes"}, **options
    )
    return scheduler.wait(job.id, WAIT)


def new_choices():
    return [ClassChoice("Crack", NEW), ClassChoice("Free", NEW)]


def boxes_of(stack, pid, name):
    projects, images, labels, _, _ = stack
    (image_id,) = [key for key, record in images.load(pid).items() if record.name == f"{name}.jpg"]
    return labels.get(pid, image_id, annotation_type=DETECTION)


def test_the_same_image_listed_twice_joins_the_boxes_and_names_the_other_listing(
    stack, pid, tmp_path, make_image
):
    one = make_image(tmp_path / "one.jpg", seed=1, size=SIZE)
    two = tmp_path / "Two.jpg"
    two.write_bytes(one.read_bytes())
    box = RawBox("Crack", (0.1, 0.1, 0.3, 0.3))
    more = RawBox("Crack", (0.5, 0.5, 0.3, 0.3))
    scan = BoxScan(
        "coco",
        [
            ImageBoxes(Candidate(one, "one.jpg", str(tmp_path)), [box, more]),
            ImageBoxes(Candidate(two, "Two.jpg", str(tmp_path)), [box, RawBox("Free", (0.0, 0.5, 0.2, 0.2))]),
        ],
    )
    result = run(stack, pid, scan, new_choices(), purpose="teach_all")
    labels = result.result["labels"]
    assert labels["in_import"] == 1 and labels["taught"] == 1 and labels["boxes"] == 3
    assert labels["merged"] == [{"image": "one.jpg", "listing": "Two.jpg", "boxes": 2, "added": 1}]
    stored = [r.name for r in stack[1].load(pid).values()]
    label = boxes_of(stack, pid, stored[0].removesuffix(".jpg"))
    assert len(label.objects) == 3 and label.complete


def test_images_without_labels_come_in_with_the_boxes_and_wait_to_be_labelled(
    stack, pid, tmp_path, make_image
):
    one = make_image(tmp_path / "one.jpg", seed=1, size=SIZE)
    rest = [make_image(tmp_path / "rest" / f"r{n}.jpg", seed=10 + n, size=SIZE) for n in range(2)]
    scan = BoxScan(
        "voc", [ImageBoxes(Candidate(one, "one.jpg", str(tmp_path)), [RawBox("Crack", (0.1, 0.1, 0.3, 0.3))])]
    )
    extra = [Candidate(path, path.name, str(path.parent)) for path in rest]
    result = run(stack, pid, scan, new_choices(), purpose="teach_all", unlabeled=extra)
    labels = result.result["labels"]
    assert result.result["counts"]["added"] == 3 and labels["taught"] == 1 and labels["unlabeled"] == 2
    assert boxes_of(stack, pid, "one").complete
    for name in ("r0", "r1"):
        label = boxes_of(stack, pid, name)
        assert not label.objects and not label.complete and label.state == "unlabeled"


def test_a_refused_box_is_listed_under_the_name_the_file_gave(stack, pid, tmp_path, make_image):
    one = make_image(tmp_path / "one.jpg", seed=1, size=SIZE)
    two = tmp_path / "Two.jpg"
    two.write_bytes(one.read_bytes())
    flat = RawBox("Crack", (0.1, 0.1, 0.0, 0.3))
    scan = BoxScan(
        "coco",
        [
            ImageBoxes(Candidate(one, "one.jpg", str(tmp_path)), [RawBox("Crack", (0.1, 0.1, 0.3, 0.3))]),
            ImageBoxes(Candidate(two, "Two.jpg", str(tmp_path)), [flat]),
        ],
    )
    result = run(stack, pid, scan, new_choices(), purpose="teach_all")
    assert {item["image"] for item in result.result["labels"]["refused_items"]} == {"Two.jpg"}


def test_boxes_of_an_unlisted_image_are_in_the_preview_and_the_report(stack, pid, tmp_path, make_image):
    one = make_image(tmp_path / "one.jpg", seed=1, size=SIZE)
    scan = BoxScan(
        "coco",
        [ImageBoxes(Candidate(one, "one.jpg", str(tmp_path)), [RawBox("Crack", (0.1, 0.1, 0.3, 0.3))])],
        unlisted_boxes=2,
    )
    classes = stack[0].get(pid).classes_of(DETECTION)
    assert build_box_preview(scan, classes).refused == {"box_image_unlisted": 2}
    result = run(stack, pid, scan, [ClassChoice("Crack", NEW)], purpose="teach_all")
    labels = result.result["labels"]
    assert labels["refused"] == {"box_image_unlisted": 2}
    assert labels["refused_items"] == [{"image": "", "reason": "box_image_unlisted"}] * 2


def test_a_yolo_folder_with_no_names_file_brings_its_boxes_under_classes_named_by_number(stack, pid, yolo):
    (yolo / "classes.txt").unlink()
    scan = scan_boxes(yolo, "yolo")
    assert scan.names == []
    result = run(stack, pid, scan, [ClassChoice("0", NEW), ClassChoice("1", NEW)], purpose="teach_all")
    assert sorted(item.name for item in stack[0].get(pid).classes_of(DETECTION)) == ["0", "1"]
    assert len(boxes_of(stack, pid, "a").objects) == 2 and result.result["labels"]["taught"] > 0


def test_a_bad_request_creates_nothing(stack, pid, yolo):
    scan = scan_boxes(yolo, "yolo")
    _, images, labels, classes, scheduler = stack
    with pytest.raises(InvalidRequest):
        submit_import_boxes(scheduler, images, labels, classes, pid, scan, [], False, {}, purpose="bogus")
    with pytest.raises(InvalidRequest):
        submit_import_boxes(scheduler, images, labels, classes, pid, scan, [], False, {}, per_class=0)
    with pytest.raises(ClassNotFound):
        resolve_choices(classes, pid, [ClassChoice("Crack", EXISTING, "c099")], None, DETECTION, boxes=True)
    with pytest.raises(TypeNotAvailable):
        resolve_choices(classes, pid, [ClassChoice("Crack", NEW)], None, "classification", boxes=True)
    with pytest.raises(TypeNotAvailable):
        resolve_choices(classes, pid, [ClassChoice("Crack", NEW)], None, DETECTION)  # classes of the image
    assert stack[0].get(pid).classes_of(DETECTION) == ()


def test_only_one_import_runs_at_a_time(stack, pid, yolo):
    _, images, labels, classes, scheduler = stack
    started, gate = threading.Event(), threading.Event()

    def hold(context):
        started.set()
        assert gate.wait(WAIT)
        return {}

    scheduler.submit("demo", hold)
    assert started.wait(WAIT)  # the lane is busy, so the first import stays queued
    scan = scan_boxes(yolo, "yolo")
    first = submit_import_boxes(scheduler, images, labels, classes, pid, scan, new_choices(), False, {})
    with pytest.raises(ImportInProgress):
        submit_import_boxes(scheduler, images, labels, classes, pid, scan, new_choices(), False, {})
    gate.set()
    scheduler.wait(first.id, WAIT)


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


def cvat_scan(tmp_path, make_image):
    for number, name in enumerate("abc", start=1):
        make_image(tmp_path / f"{name}.jpg", seed=number, size=SIZE)
    box = '<box label="Crack" xtl="10" ytl="5" xbr="30" ybr="15"/>'
    (tmp_path / "cvat.xml").write_text(
        f'<annotations><image id="0" name="a.jpg">{box}</image>'
        f'<image id="1" name="b.jpg">{box}<polygon label="Crack" points="1,1;2,2;3,1"/></image>'
        '<image id="2" name="c.jpg"/></annotations>',
        encoding="utf-8",
    )
    return scan_boxes(tmp_path / "cvat.xml", "cvat")


def yolo_scan(tmp_path, make_image):
    for number, name in enumerate("abc", start=1):
        make_image(tmp_path / "images" / f"{name}.jpg", seed=number, size=SIZE)
    (tmp_path / "labels").mkdir()
    (tmp_path / "labels" / "a.txt").write_text("0 0.2 0.2 0.2 0.2\n", encoding="utf-8")
    (tmp_path / "labels" / "b.txt").write_text(
        "0 0.2 0.2 0.2 0.2\n1 0.5 0.5\n", encoding="utf-8"
    )  # a bad line
    (tmp_path / "labels" / "c.txt").write_text("", encoding="utf-8")
    (tmp_path / "classes.txt").write_text("Crack\nFree\n", encoding="utf-8")
    return scan_boxes(tmp_path, "yolo")


SCANS = [
    pytest.param(coco_scan, id="coco"),
    pytest.param(cvat_scan, id="cvat"),
    pytest.param(yolo_scan, id="yolo"),
]


@pytest.mark.parametrize("make_scan", SCANS)
def test_the_files_that_list_every_object_mark_images_complete_or_no_object(
    stack, pid, tmp_path, make_image, make_scan
):
    scan = make_scan(tmp_path, make_image)
    result = run(stack, pid, scan, [ClassChoice("Crack", NEW)], purpose="teach_all")
    report = result.result["labels"]
    assert report["all_listed"] is True and report["complete"] == 2
    assert report["refused"]  # the shape or line the reader refused is reported
    first, second, third = (boxes_of(stack, pid, name) for name in "abc")
    assert (first.state, first.complete) == ("labeled", True) and len(first.objects) == 1
    assert (second.state, second.complete) == ("labeled", False)  # a refused shape: an object is missing
    assert (third.state, third.complete, third.objects) == ("labeled", True, ())  # No object


@pytest.mark.parametrize("make_scan", SCANS)
def test_without_the_option_the_images_stay_in_progress(stack, pid, tmp_path, make_image, make_scan):
    scan = make_scan(tmp_path, make_image)
    result = run(stack, pid, scan, [ClassChoice("Crack", NEW)], purpose="teach_all", all_listed=False)
    report = result.result["labels"]
    assert report["all_listed"] is False and report["complete"] == 0
    first, second, third = (boxes_of(stack, pid, name) for name in "abc")
    assert (first.state, first.complete) == ("labeled", False) and len(first.objects) == 1
    assert (second.state, second.complete) == ("labeled", False)
    assert (third.state, third.complete) == ("unlabeled", False)  # nothing was said: to label


def test_an_imported_in_progress_image_never_reaches_the_detection_dataset(stack, pid, tmp_path, make_image):
    scan = yolo_scan(tmp_path, make_image)
    run(stack, pid, scan, [ClassChoice("Crack", NEW)], purpose="teach_all", all_listed=False)
    assert stack[2].box_dataset(pid) == []  # In progress, or to label: nothing teaches detection
    again = run(
        stack, pid, scan, [ClassChoice("Crack", NEW)], purpose="teach_all", replace=True, all_listed=True
    )
    assert again.state == "done"
    view = {line["image_id"]: line for line in stack[2].box_dataset(pid)}
    # a (Complete) and c (No object) teach; b, with a refused line, stays In progress
    assert sorted(len(line["objects"]) for line in view.values()) == [0, 1]


@pytest.mark.parametrize("source", ["coco", "yolo", "cvat"])
def test_the_report_counts_the_geometry_issues_of_the_imported_boxes(
    stack, pid, tmp_path, make_image, source
):
    one = make_image(tmp_path / "one.jpg", seed=1, size=SIZE)
    two = make_image(tmp_path / "two.jpg", seed=2, size=SIZE)
    box = RawBox("Crack", (0.2, 0.2, 0.3, 0.3))
    edge = RawBox("Crack", (0.0, 0.5, 0.2, 0.2))
    scan = BoxScan(
        source,
        [
            ImageBoxes(Candidate(one, "one.jpg", str(tmp_path)), [box, box, edge]),
            ImageBoxes(Candidate(two, "two.jpg", str(tmp_path)), [RawBox("Crack", (0.4, 0.4, 0.2, 0.2))]),
        ],
    )
    result = run(stack, pid, scan, new_choices(), purpose="teach_all")
    assert result.result["labels"]["geometry"] == {
        "images": 1,
        "issues": 1,
        "kinds": {"duplicate": 1},
    }
