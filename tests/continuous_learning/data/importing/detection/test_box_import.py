import json
import threading
from pathlib import Path

import pytest

from continuous_learning.core.errors import (
    BoxFormatUnknown,
    ClassNotFound,
    FileNotFound,
    ImportInProgress,
    InvalidRequest,
    TypeNotAvailable,
)
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.importing.classification.labeled_import import (
    EXISTING,
    IGNORE,
    NEW,
    ClassChoice,
    resolve_choices,
)
from continuous_learning.data.importing.detection.box_import import (
    build_box_plan,
    build_box_preview,
    check_source,
    detect_format,
    is_outside,
    scan_boxes,
    submit_import_boxes,
)
from continuous_learning.data.importing.detection.box_scan import BoxScan, ImageBoxes, RawBox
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


def test_the_preview_counts_names_images_and_what_the_format_says(stack, pid, yolo):
    _, _, _, classes, _ = stack
    classes.add(pid, "free", annotation_type=DETECTION)
    preview = build_box_preview(scan_boxes(yolo, "yolo"), stack[0].get(pid).classes_of(DETECTION))
    assert (preview.format, preview.images, preview.with_boxes, preview.without_boxes) == ("yolo", 6, 5, 1)
    assert (preview.complete, preview.boxes, preview.unlisted, preview.refused) == (
        6,
        7,
        0,
        {"box_outside": 1, "box_degenerate": 1},
    )  # the box outside and the flat one are refused
    crack, free = preview.groups
    assert (crack.name, crack.boxes, crack.images, crack.example) == ("Crack", 4, 4, "a.jpg")
    assert crack.suggestion.action == NEW and crack.suggestion.name == "Crack"
    assert free.suggestion.action == EXISTING and free.suggestion.class_id == "c001"  # matched ignoring case
    assert preview.names == ["Crack", "Free"] and preview.names_file is not None


def test_the_preview_counts_each_image_once_for_the_draw_of_what_teaches(stack, pid, yolo):
    """Crack is in 4 images and Free in 3, but each image is drawn for its rarest name (#882)."""
    preview = build_box_preview(scan_boxes(yolo, "yolo"), stack[0].get(pid).classes_of(DETECTION))
    crack, free = preview.groups
    assert (crack.images, free.images) == (4, 3)
    assert (crack.drawn, free.drawn) == (2, 3) and crack.drawn + free.drawn == preview.with_boxes


def test_the_preview_counts_the_boxes_that_would_be_cut_to_the_image(stack, pid):
    boxes = [
        RawBox("a", (0.1, 0.1, 0.2, 0.2)),  # inside
        RawBox("a", (-0.05, 0.1, 0.2, 0.2)),  # starts outside: clipped
        RawBox("a", (0.9, 0.9, 0.3, 0.3)),  # ends outside: clipped
        RawBox("a", (1.5, 0.1, 0.2, 0.2)),  # entirely outside: refused at apply, not clipped
        RawBox("a", (0.1, 0.1, 0.0, 0.2)),  # no area: refused at apply, not clipped
        RawBox("a", (0.1, 0.1, float("nan"), 0.2)),
    ]
    scan = BoxScan("coco", [ImageBoxes(Candidate(Path("a.jpg"), "a.jpg", ""), boxes)])
    classes = stack[0].get(pid).classes_of(DETECTION)
    assert build_box_preview(scan, classes).clipped == 2


def test_the_preview_follows_the_all_listed_option_and_refuses_a_box_with_no_area(stack, pid):
    scan = BoxScan(
        "coco",
        [
            ImageBoxes(Candidate(Path("a.jpg"), "a.jpg", ""), [RawBox("a", (0.1, 0.1, 0.2, 0.2))]),
            ImageBoxes(Candidate(Path("b.jpg"), "b.jpg", ""), [RawBox("a", (0.1, 0.1, 0.0, 0.2))]),
            ImageBoxes(Candidate(Path("c.jpg"), "c.jpg", ""), []),
        ],
    )
    classes = stack[0].get(pid).classes_of(DETECTION)
    listed = build_box_preview(scan, classes)
    assert listed.complete == 2  # a is complete, c is No object; b is left In progress like the apply does
    assert listed.refused == {"box_degenerate": 1}
    assert listed.boxes == 1 and listed.with_boxes == 1
    assert build_box_preview(scan, classes, all_listed=False).complete == 0


def test_the_preview_refuses_a_box_entirely_outside_the_image_like_the_apply(stack, pid):
    outside = Candidate(Path("a.jpg"), "a.jpg", "")
    only = Candidate(Path("b.jpg"), "b.jpg", "")
    scan = BoxScan(
        "coco",
        [
            ImageBoxes(outside, [RawBox("a", (0.1, 0.1, 0.2, 0.2)), RawBox("a", (1.5, 0.1, 0.2, 0.2))]),
            ImageBoxes(only, [RawBox("a", (-0.3, 0.1, 0.2, 0.2)), RawBox("b", (0.1, 1.0, 0.2, 0.2))]),
        ],
    )
    preview = build_box_preview(scan, stack[0].get(pid).classes_of(DETECTION))
    assert preview.refused == {"box_outside": 3}
    assert preview.boxes == 1 and [(g.name, g.boxes, g.images) for g in preview.groups] == [("a", 1, 1)]
    assert preview.images == 2 and preview.with_boxes == 1 and preview.without_boxes == 1


@pytest.mark.parametrize(
    ("bbox", "outside"),
    [
        ((0.1, 0.1, 0.2, 0.2), False),
        ((-0.1, 0.1, 0.3, 0.2), False),
        ((-0.3, 0.1, 0.2, 0.2), True),
        ((0.1, 1.2, 0.2, 0.2), True),
        ((0.1, 0.1, 0.0, 0.2), False),
        ((0.1, 0.1, float("nan"), 0.2), False),
        ((0.1, 0.1), False),
    ],
)
def test_is_outside_only_for_a_box_with_an_area_and_nothing_inside(bbox, outside):
    assert is_outside(bbox) is outside


def test_the_preview_suggests_the_shared_prefix_only_when_asked(stack, pid):
    scan = BoxScan(
        "coco",
        [
            ImageBoxes(
                Candidate(Path("a.jpg"), "a.jpg", ""),
                [RawBox("MT_Crack", (0, 0, 1, 1)), RawBox("MT_Free", (0, 0, 1, 1))],
            )
        ],
    )
    classes = stack[0].get(pid).classes_of(DETECTION)
    assert build_box_preview(scan, classes).groups[0].label == "MT_Crack"
    stripped = build_box_preview(scan, classes, use_prefix=True)
    assert (stripped.prefix, stripped.strip_prefix, stripped.groups[0].label) == ("MT_", True, "Crack")


def test_the_plan_skips_the_boxes_of_an_ignored_name(yolo):
    scan = scan_boxes(yolo, "yolo")
    plan = build_box_plan(scan, {"crack": "c001", "free": None}, ("Crack",), False)
    assert plan.skipped == 3 and plan.created == ("Crack",)
    assert [len(item.boxes) for item in plan.images] == [1, 0, 1, 3, 0, 1]
    assert [item.complete for item in plan.images] == [
        True,
        True,
        True,
        True,
        False,
        True,
    ]  # e had only an ignored box


def test_teaching_from_all_sets_boxes_complete_and_reports_what_was_refused(stack, pid, yolo):
    result = run(stack, pid, scan_boxes(yolo, "yolo"), new_choices(), purpose="teach_all")
    assert result.state == "done"
    report = result.result["labels"]
    assert (report["taught"], report["reference"], report["set"], report["boxes"]) == (6, 0, 6, 7)
    assert report["classes_created"] == ["Crack", "Free"] and report["complete"] == 6
    assert report["refused"] == {"box_degenerate": 1, "box_outside": 1}
    assert report["refused_items"] == [
        {"image": "d.jpg", "reason": "box_degenerate"},
        {"image": "d.jpg", "reason": "box_outside"},
    ]
    assert report["format"] == "yolo" and report["skipped"] == 0
    first = boxes_of(stack, pid, "a")
    assert [(item["class"], item["source"], item["via"]) for item in first.objects] == [
        ("c001", "human", "import"),
        ("c002", "human", "import"),
    ]
    assert first.objects[0]["bbox"] == [0.1, 0.1, 0.2, 0.2] and first.complete
    clamped = boxes_of(stack, pid, "d").objects
    assert len(clamped) == 1 and clamped[0]["bbox"] == pytest.approx([0.8, 0.7, 0.2, 0.3])
    empty = boxes_of(stack, pid, "b")
    assert empty.complete and empty.objects == () and empty.state == "labeled"
    assert stack[2].summary(pid, annotation_type=DETECTION).labeled == 6


def test_an_image_whose_only_box_is_refused_stays_unlabeled(stack, pid, yolo):
    (yolo / "labels" / "b.txt").write_text("1 0.1 0.1 0.0 0.0\n", encoding="utf-8")  # only a degenerate box
    result = run(stack, pid, scan_boxes(yolo, "yolo"), new_choices(), purpose="teach_all")
    assert result.result["labels"]["unlabeled"] == 1 and result.result["labels"]["complete"] == 5
    assert boxes_of(stack, pid, "b").state == "unlabeled"


def test_teaching_from_a_few_keeps_the_rest_as_hidden_reference(stack, pid, yolo):
    result = run(
        stack, pid, scan_boxes(yolo, "yolo"), new_choices(), purpose="teach_some", per_class=1, seed=3
    )
    report = result.result["labels"]
    assert report["taught"] + report["reference"] == 6 and 0 < report["taught"] < 6
    assert report["purpose"] == "teach_some" and report["seed"] == 3 and report["reference_boxes"] > 0
    labels = stack[2]
    reference = labels.reference_ids(pid, DETECTION)
    taught = labels.labeled_ids(pid, DETECTION)
    assert len(reference) == report["reference"] and not reference & taught
    view = {line["image_id"] for line in labels.box_dataset(pid)}
    assert view == taught  # the reference never reaches the dataset view
    hidden = next(iter(reference))
    record = labels.get(pid, hidden, annotation_type=DETECTION)
    assert record.state == "unlabeled" and record.objects == () and record.reference.via == "measure_some"
    again = run(
        stack, pid, scan_boxes(yolo, "yolo"), new_choices(), purpose="teach_some", per_class=1, seed=3
    )
    assert again.result["labels"]["same"] == report["taught"]  # importing again keeps the choice
    assert again.result["labels"]["taught"] == report["taught"]


def test_measuring_all_writes_no_label(stack, pid, yolo):
    result = run(stack, pid, scan_boxes(yolo, "yolo"), new_choices(), purpose="measure_all")
    report = result.result["labels"]
    assert (report["taught"], report["reference"], report["boxes"], report["reference_boxes"]) == (0, 6, 0, 7)
    assert report["complete"] == 6
    labels = stack[2]
    assert labels.summary(pid, annotation_type=DETECTION).labeled == 0 and labels.box_dataset(pid) == []
    assert boxes_of(stack, pid, "a").reference.via == "measure_all"
    assert boxes_of(stack, pid, "b").reference.complete


def test_a_label_the_image_already_has_is_kept_or_replaced_and_reported(stack, pid, yolo):
    run(stack, pid, scan_boxes(yolo, "yolo"), new_choices(), purpose="teach_all")
    (yolo / "labels" / "c.txt").write_text("1 0.5 0.5 0.4 0.4\n1 0.2 0.2 0.1 0.1\n", encoding="utf-8")
    kept = run(stack, pid, scan_boxes(yolo, "yolo"), new_choices(), purpose="teach_all")
    assert kept.result["labels"]["kept"] == 1 and kept.result["labels"]["same"] == 5
    assert kept.result["labels"]["conflicts"] == [{"image": "c.jpg", "from": 1, "to": 2, "kept": True}]
    assert len(boxes_of(stack, pid, "c").objects) == 1
    replaced = run(stack, pid, scan_boxes(yolo, "yolo"), new_choices(), replace=True, purpose="teach_all")
    assert replaced.result["labels"]["replaced"] == 1
    assert replaced.result["labels"]["conflicts"] == [{"image": "c.jpg", "from": 1, "to": 2, "kept": False}]
    assert [item["class"] for item in boxes_of(stack, pid, "c").objects] == ["c002", "c002"]


def test_an_ignored_name_imports_the_image_without_its_boxes(stack, pid, yolo):
    result = run(
        stack,
        pid,
        scan_boxes(yolo, "yolo"),
        [ClassChoice("Crack", NEW), ClassChoice("Free", IGNORE)],
        purpose="teach_all",
    )
    report = result.result["labels"]
    assert report["skipped"] == 3 and report["classes_created"] == ["Crack"]
    assert [item["class"] for item in boxes_of(stack, pid, "a").objects] == ["c001"]
    assert boxes_of(stack, pid, "e").state == "unlabeled"  # all its boxes were ignored: not complete either
    nothing = run(stack, pid, scan_boxes(yolo, "yolo"), [], purpose="teach_all")  # no choice: all ignored
    assert nothing.result["labels"]["skipped"] == 9 and nothing.result["labels"]["same"] == 1


def test_the_same_image_listed_twice_with_other_boxes_keeps_the_first(stack, pid, tmp_path, make_image):
    one = make_image(tmp_path / "one.jpg", seed=1, size=SIZE)
    two = tmp_path / "two.jpg"
    two.write_bytes(one.read_bytes())
    box = RawBox("Crack", (0.1, 0.1, 0.3, 0.3))
    other = RawBox("Crack", (0.5, 0.5, 0.3, 0.3))
    scan = BoxScan(
        "coco",
        [
            ImageBoxes(Candidate(one, "one.jpg", str(tmp_path)), [box]),
            ImageBoxes(Candidate(two, "two.jpg", str(tmp_path)), [other]),
        ],
    )
    result = run(stack, pid, scan, [ClassChoice("Crack", NEW)], purpose="teach_all")
    assert result.result["labels"]["in_import"] == 1 and result.result["labels"]["taught"] == 1
    assert boxes_of(stack, pid, "one").objects[0]["bbox"] == [0.1, 0.1, 0.3, 0.3]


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


def test_the_format_is_told_from_the_path_and_checked_against_it(tmp_path, yolo):
    coco = tmp_path / "a.json"
    coco.write_text("{}", encoding="utf-8")
    cvat = tmp_path / "a.xml"
    cvat.write_text("<annotations/>", encoding="utf-8")
    assert (detect_format(coco), detect_format(cvat), detect_format(yolo)) == ("coco", "cvat", "yolo")
    assert detect_format(coco, "cvat") == "cvat"
    odd = tmp_path / "a.txt"
    odd.write_text("x", encoding="utf-8")
    with pytest.raises(BoxFormatUnknown):
        detect_format(odd)
    with pytest.raises(BoxFormatUnknown):
        scan_boxes(coco, "yolo")  # a folder is needed
    with pytest.raises(BoxFormatUnknown):
        scan_boxes(yolo, "coco")  # a file is needed
    with pytest.raises(BoxFormatUnknown):
        scan_boxes(coco, "bogus")


def test_the_source_must_exist_and_be_readable(tmp_path, yolo):
    assert check_source(str(yolo)) == yolo.resolve()
    assert check_source(str(yolo / "classes.txt")).name == "classes.txt"
    with pytest.raises(FileNotFound):
        check_source(str(tmp_path / "missing.json"))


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
        {"id": 3, "image_id": 2, "category_id": 1, "bbox": [50, 10, 20, 10], "iscrowd": 1},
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


def test_an_image_whose_boxes_were_all_ignored_is_not_marked_no_object(stack, pid, yolo):
    result = run(
        stack, pid, scan_boxes(yolo, "yolo"), [ClassChoice("Crack", NEW), ClassChoice("Free", IGNORE)]
    )
    assert boxes_of(stack, pid, "e").state == "unlabeled"  # its only box was ignored
    assert boxes_of(stack, pid, "b").complete  # the empty label file is No object
    assert result.result["labels"]["unlabeled"] >= 1


def test_the_preview_counts_the_images_that_would_be_marked_complete(stack, pid, tmp_path, make_image):
    classes = stack[0].get(pid).classes_of(DETECTION)
    preview = build_box_preview(coco_scan(tmp_path, make_image), classes)
    assert (preview.images, preview.with_boxes, preview.without_boxes, preview.complete) == (3, 2, 1, 2)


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
