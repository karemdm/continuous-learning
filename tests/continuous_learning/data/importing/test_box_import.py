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
from continuous_learning.data.images import Candidate, Images
from continuous_learning.data.importing.box_import import (
    build_box_plan,
    build_box_preview,
    check_source,
    detect_format,
    is_outside,
    scan_boxes,
    submit_import_boxes,
)
from continuous_learning.data.importing.box_scan import BoxScan, ImageBoxes, RawBox
from continuous_learning.data.importing.labeled_import import (
    EXISTING,
    IGNORE,
    NEW,
    ClassChoice,
    resolve_choices,
)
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
        1,
        8,
        0,
        {"box_outside": 1},
    )  # the box entirely outside is refused
    crack, free = preview.groups
    assert (crack.name, crack.boxes, crack.images, crack.example) == ("Crack", 5, 4, "a.jpg")
    assert crack.suggestion.action == NEW and crack.suggestion.name == "Crack"
    assert free.suggestion.action == EXISTING and free.suggestion.class_id == "c001"  # matched ignoring case
    assert preview.names == ["Crack", "Free"] and preview.names_file is not None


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
    assert [item.complete for item in plan.images] == [False, True, False, False, False, False]


def test_teaching_from_all_sets_boxes_complete_and_reports_what_was_refused(stack, pid, yolo):
    result = run(stack, pid, scan_boxes(yolo, "yolo"), new_choices(), purpose="teach_all")
    assert result.state == "done"
    report = result.result["labels"]
    assert (report["taught"], report["reference"], report["set"], report["boxes"]) == (6, 0, 6, 7)
    assert report["classes_created"] == ["Crack", "Free"] and report["complete"] == 1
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
    assert first.objects[0]["bbox"] == [0.1, 0.1, 0.2, 0.2] and not first.complete
    clamped = boxes_of(stack, pid, "d").objects
    assert len(clamped) == 1 and clamped[0]["bbox"] == pytest.approx([0.8, 0.7, 0.2, 0.3])
    empty = boxes_of(stack, pid, "b")
    assert empty.complete and empty.objects == () and empty.state == "labeled"
    assert stack[2].summary(pid, annotation_type=DETECTION).labeled == 6


def test_images_with_no_box_that_the_format_does_not_mark_stay_unlabeled(stack, pid, yolo):
    (yolo / "labels" / "b.txt").write_text("1 0.1 0.1 0.0 0.0\n", encoding="utf-8")  # only a degenerate box
    result = run(stack, pid, scan_boxes(yolo, "yolo"), new_choices(), purpose="teach_all")
    assert result.result["labels"]["unlabeled"] == 1 and result.result["labels"]["complete"] == 0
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
    assert report["complete"] == 1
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
