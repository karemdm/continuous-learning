import json

from continuous_learning.data.formats.box_scan import BoxScan, ImageBoxes, RawBox
from continuous_learning.data.formats.export_marks import (
    IN_PROGRESS_LIST,
    MANIFEST_FILE,
    MEASURE_LIST,
    UNLABELED_LIST,
    mark_boxes,
    mark_shapes,
    read_marks,
)
from continuous_learning.data.formats.shape_scan import ImageShapes, ShapeScan
from continuous_learning.projects.image_records import Candidate

SIZE = (40, 30)


def write_manifest(root, data):
    root.mkdir(parents=True, exist_ok=True)
    (root / MANIFEST_FILE).write_text(json.dumps({"format_version": 1, **data}), encoding="utf-8")


def entry(path, boxes=()):
    return ImageBoxes(Candidate(path, path.name, str(path.parent)), list(boxes))


def test_the_manifest_is_read_from_the_export_from_a_file_in_it_and_from_its_annotations(tmp_path):
    write_manifest(tmp_path, {UNLABELED_LIST: ["images/a.jpg"], IN_PROGRESS_LIST: ["images/b.jpg"]})
    (tmp_path / "annotations").mkdir()
    for source in (tmp_path, tmp_path / "annotations.json", tmp_path / "annotations"):
        marks = read_marks(source)
        assert marks.unlabeled == {(tmp_path / "images" / "a.jpg").resolve()}
        assert marks.in_progress == {(tmp_path / "images" / "b.jpg").resolve()}


def test_the_manifest_tells_which_images_teach_and_which_are_kept_to_measure(tmp_path, make_image):
    images = tmp_path / "images"
    for name in ("a.jpg", "b.jpg"):
        make_image(images / name, size=SIZE)
    box = RawBox("cat", (0.1, 0.1, 0.2, 0.2))

    def scan():
        return BoxScan("coco", [entry(images / "a.jpg", [box]), entry(images / "b.jpg", [box])])

    write_manifest(tmp_path, {MEASURE_LIST: ["images/b.jpg"]})
    marks = read_marks(tmp_path)
    assert marks.roles and marks.measure == {(images / "b.jpg").resolve()}
    assert [item.role for item in mark_boxes(scan(), tmp_path).images] == ["teach", "measure"]
    write_manifest(tmp_path, {MEASURE_LIST: []})  # an export with nothing kept to measure: all teach
    assert [item.role for item in mark_boxes(scan(), tmp_path).images] == ["teach", "teach"]
    write_manifest(tmp_path, {})  # a manifest that does not know the roles leaves them to the import
    assert not read_marks(tmp_path).roles
    assert [item.role for item in mark_boxes(scan(), tmp_path).images] == [None, None]


def test_a_manifest_of_another_tool_or_a_path_out_of_the_export_is_ignored(tmp_path):
    (tmp_path / MANIFEST_FILE).write_text(json.dumps({UNLABELED_LIST: ["images/a.jpg"]}), encoding="utf-8")
    assert not read_marks(tmp_path).unlabeled
    (tmp_path / MANIFEST_FILE).write_text("{not json", encoding="utf-8")
    assert not read_marks(tmp_path).unlabeled
    write_manifest(tmp_path, {UNLABELED_LIST: ["../a.jpg", "/a.jpg", "images\\a.jpg", 3, ""]})
    assert not read_marks(tmp_path).unlabeled


def test_without_a_manifest_the_scan_is_left_as_read(tmp_path):
    scan = BoxScan("yolo", [entry(tmp_path / "a.jpg")], background=1)
    assert mark_boxes(scan, tmp_path) is scan


def test_the_images_a_manifest_lists_are_not_marked_complete_and_the_unlabeled_come_back(
    tmp_path, make_image
):
    images = tmp_path / "images"
    for name in ("a.jpg", "b.jpg", "c.jpg", "d.jpg"):
        make_image(images / name, size=SIZE)
    listed = ["images/a.jpg", "images/c.jpg", "images/gone.jpg"]
    write_manifest(tmp_path, {UNLABELED_LIST: listed, IN_PROGRESS_LIST: ["images/b.jpg"]})
    box = RawBox("cat", (0.1, 0.1, 0.2, 0.2))
    found = [entry(images / "a.jpg"), entry(images / "b.jpg", [box]), entry(images / "d.jpg")]
    marked = mark_boxes(BoxScan("yolo", found, unlisted=1, background=2), tmp_path)
    assert [(item.candidate.name, item.in_progress) for item in marked.images] == [
        ("a.jpg", True),
        ("b.jpg", True),
        ("d.jpg", False),
        ("c.jpg", True),  # not in the annotation file: added with no box
    ]
    assert (marked.unlabeled, marked.unlisted, marked.background) == (2, 0, 1)
    assert marked.images[1].boxes == [box]


def test_an_unlabeled_image_of_shapes_is_added_with_its_size(tmp_path, make_image):
    make_image(tmp_path / "images" / "a.jpg", size=SIZE)
    write_manifest(tmp_path, {UNLABELED_LIST: ["images/a.jpg"]})
    marked = mark_shapes(ShapeScan("coco", [], unlisted=1), tmp_path / "annotations.json")
    assert [(item.candidate.name, item.size, item.in_progress) for item in marked.images] == [
        ("a.jpg", SIZE, True)
    ]
    assert isinstance(marked.images[0], ImageShapes) and (marked.unlabeled, marked.unlisted) == (1, 0)
