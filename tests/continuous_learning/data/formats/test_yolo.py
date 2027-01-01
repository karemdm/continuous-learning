"""Tests of ``data/formats/yolo.py``."""

import pytest

from continuous_learning.data.formats import yolo as yolo_format
from continuous_learning.data.formats.box_scan import RawBox
from continuous_learning.data.formats.shape_scan import RINGS, SHAPE_INVALID, SHAPE_KIND
from continuous_learning.data.formats.yolo import (
    parse_line,
    parse_seg_line,
    parse_yaml_names,
    read_names,
    scan_yolo,
    scan_yolo_shapes,
    yolo_classes,
    yolo_label_candidates,
    yolo_numbers,
)
from continuous_learning.projects.project_models import ProjectClass

SIZE = (100, 50)


def test_the_names_of_a_yaml_come_from_a_list_or_a_map():
    assert parse_yaml_names("path: x\nnames: ['Crack', \"Free\", Blow]\nnc: 3") == ["Crack", "Free", "Blow"]
    assert parse_yaml_names("names:\n  - Crack\n  - 'Free'  # comment\nnc: 2") == ["Crack", "Free"]
    assert parse_yaml_names("names:\n  0: Crack\n  2: Blow\n") == ["Crack", "1", "Blow"]
    assert parse_yaml_names("names:\n") is None
    assert parse_yaml_names("train: x") is None
    assert parse_yaml_names("names: []") is None
    assert parse_yaml_names("names: ['a, b', \"c\", d]") == ["a, b", "c", "d"]
    assert parse_yaml_names("names: {0: Crack, 2: 'Blow, big'}") == ["Crack", "1", "Blow, big"]
    assert parse_yaml_names("names: {a: Crack}") is None


def test_a_line_is_a_box_a_box_with_confidence_a_polygon_or_wrong():
    names = ["Crack", "Free"]
    assert parse_line("1 0.5 0.5 0.2 0.4", names) == RawBox("Free", (0.4, 0.3, 0.2, 0.4))
    assert parse_line("0 0.5 0.5 0.2 0.4 0.93", names) == RawBox("Crack", (0.4, 0.3, 0.2, 0.4))
    assert (
        parse_line("5 0.5 0.5 0.2 0.4", names) == "box_category_unknown"
    )  # no class is made from the number
    assert parse_line("5 0.5 0.5 0.2 0.4", []).name == "5"  # no names at all: the number is the name
    assert parse_line("0 0.1 0.1 0.9 0.1 0.9 0.9 0.1 0.9", names) == "box_shape"
    for line in (
        "0 0.5 0.5 0.2",
        "x 0.5 0.5 0.2 0.4",
        "0 a 0.5 0.2 0.4",
        "0 nan 0.5 0.2 0.4",
        "-1 0.5 0.5 0.2 0.4",
        "\u00b2 0.5 0.5 0.2 0.4",
    ):
        assert parse_line(line, names) == "box_invalid"


def test_a_polygon_becomes_the_box_around_it_when_the_import_asks_for_that():
    names = ["Crack", "Free"]
    line = "1 0.10 0.20 0.90 0.20 0.90 0.80 0.10 0.80"
    assert parse_line(line, names) == "box_shape"  # a detection import does not guess unless asked
    made = parse_line(line, names, polygons_as_boxes=True)
    assert isinstance(made, RawBox) and made.name == "Free"
    assert made.bbox == pytest.approx((0.1, 0.2, 0.8, 0.6))
    assert parse_line("0 0.1 0.2 0.3 0.4 0.5 0.6 0.7", names, polygons_as_boxes=True) == "box_invalid"
    assert parse_line("0 0.1 0.2 nan 0.9 0.9 0.9 0.1 0.5", names, polygons_as_boxes=True) == "box_invalid"
    assert parse_line("\u00b2 0.1 0.2 0.9 0.2 0.9 0.8", names, polygons_as_boxes=True) == "box_invalid"


def test_a_yolo_seg_folder_is_read_as_boxes_only_when_asked(tmp_path, make_image):
    root = tmp_path / "seg"
    root.mkdir()
    make_image(root / "a.jpg", seed=1, size=SIZE)
    (root / "a.txt").write_text("0 0.10 0.10 0.90 0.10 0.90 0.90 0.10 0.90\n", encoding="utf-8")
    (root / "classes.txt").write_text("Crack\n", encoding="utf-8")
    refused = scan_yolo(root)
    assert refused.images[0].boxes == [] and refused.images[0].refused == ["box_shape"]
    read = scan_yolo(root, polygons_as_boxes=True)
    assert [box.name for box in read.images[0].boxes] == ["Crack"]
    assert read.images[0].boxes[0].bbox == pytest.approx((0.1, 0.1, 0.8, 0.8))
    assert read.images[0].refused == []
    assert refused.polygons == 1 and read.polygons == 1  # counted whether read or not


def test_a_yolo_folder_of_boxes_has_no_polygons(tmp_path, make_image):
    root = tmp_path / "det"
    root.mkdir()
    make_image(root / "a.jpg", seed=1, size=SIZE)
    (root / "a.txt").write_text("0 0.5 0.5 0.2 0.2\n0 0.5 0.5 0.2 0.2 0.9\nbad\n", encoding="utf-8")
    assert scan_yolo(root).polygons == 0


def test_the_label_is_next_to_the_image_or_in_the_mirrored_labels_folder(tmp_path):
    root = tmp_path / "set"
    assert yolo_label_candidates(root / "a.jpg", root) == [root / "a.txt"]
    assert yolo_label_candidates(root / "images" / "train" / "a.jpg", root) == [
        root / "images" / "train" / "a.txt",
        root / "labels" / "train" / "a.txt",
    ]
    images = tmp_path / "images"
    assert yolo_label_candidates(images / "sub" / "a.jpg", images)[1] == tmp_path / "labels" / "sub" / "a.txt"
    assert (
        yolo_label_candidates(images / "sub" / "a.jpg", images / "sub")[1]
        == tmp_path / "labels" / "sub" / "a.txt"
    )


def build(root, make_image):
    for number, name in enumerate(("a", "b", "c", "d"), start=1):
        make_image(root / "images" / f"{name}.jpg", seed=number, size=SIZE)
    labels = root / "labels"
    labels.mkdir()
    (labels / "a.txt").write_text("0 0.2 0.2 0.2 0.2\n1 0.65 0.3 0.3 0.4\n", encoding="utf-8")
    (labels / "b.txt").write_text("", encoding="utf-8")  # nothing here: the format says so
    (labels / "c.txt").write_text("0 0.1 0.1 0.9 0.1 0.9 0.9\nbad\n", encoding="utf-8")
    (root / "classes.txt").write_text("Crack\nFree\n", encoding="utf-8")  # d has no label file


def test_a_yolo_folder_gives_boxes_empty_files_and_what_was_left_out(tmp_path, make_image):
    root = tmp_path / "set"
    build(root, make_image)
    scan = scan_yolo(root)
    assert scan.format == "yolo" and scan.names == ["Crack", "Free"]
    assert (scan.unlisted, scan.background) == (0, 1)
    assert scan.names_file == str(root / "classes.txt")
    a, b, c, d = scan.images
    assert [item.candidate.name for item in scan.images] == ["a.jpg", "b.jpg", "c.jpg", "d.jpg"]
    assert [box.name for box in a.boxes] == ["Crack", "Free"]
    assert b.boxes == [] and (d.boxes, d.refused) == ([], [])  # d has no label file: a background image
    assert (c.boxes, c.refused) == ([], ["box_shape", "box_invalid"])


def test_a_folder_with_no_label_file_at_all_imports_nothing(tmp_path, make_image):
    for number, name in enumerate("ab"):
        make_image(tmp_path / f"{name}.jpg", seed=number, size=SIZE)
    boxes, shapes = scan_yolo(tmp_path), scan_yolo_shapes(tmp_path)
    assert (boxes.images, boxes.unlisted, boxes.background) == ([], 2, 0)
    assert (shapes.images, shapes.unlisted, shapes.background) == ([], 2, 0)


def test_choosing_the_images_folder_finds_the_sibling_labels(tmp_path, make_image):
    root = tmp_path / "set"
    build(root, make_image)
    scan = scan_yolo(root / "images")
    assert [item.candidate.name for item in scan.images] == ["a.jpg", "b.jpg", "c.jpg", "d.jpg"]
    assert scan.names == ["Crack", "Free"]  # classes.txt is in the parent folder


def test_the_names_without_a_file_are_the_numbers(tmp_path, make_image):
    make_image(tmp_path / "a.jpg", seed=1, size=SIZE)
    (tmp_path / "a.txt").write_text("3 0.5 0.5 0.5 0.5\n", encoding="utf-8")
    scan = scan_yolo(tmp_path)
    assert scan.names == [] and scan.names_file is None and scan.images[0].boxes[0].name == "3"


def test_a_names_file_is_read_from_a_yaml(tmp_path, make_image):
    make_image(tmp_path / "a.jpg", seed=1, size=SIZE)
    (tmp_path / "a.txt").write_text("1 0.5 0.5 0.5 0.5\n", encoding="utf-8")
    (tmp_path / "data.yaml").write_text("names:\n  0: Crack\n  1: Free\n", encoding="utf-8")
    assert scan_yolo(tmp_path).images[0].boxes[0].name == "Free"


def test_a_label_file_that_is_not_text_is_named_and_its_image_has_no_box(tmp_path, make_image):
    (tmp_path / "labels").mkdir()
    for name in ("a", "b"):
        make_image(tmp_path / f"{name}.jpg", seed=1, size=SIZE)
    (tmp_path / "a.txt").write_bytes(b"\xff\xfe\x00bad")
    (tmp_path / "b.txt").write_text("0 0.5 0.5 0.5 0.5\n", encoding="utf-8")
    scan = scan_yolo(tmp_path)
    assert scan.unreadable == ["a.txt"]
    by_name = {entry.candidate.name: entry for entry in scan.images}
    assert (by_name["a.jpg"].boxes, by_name["a.jpg"].refused) == ([], ["box_unreadable"])
    assert len(by_name["b.jpg"].boxes) == 1 and not by_name["b.jpg"].refused


def test_a_label_file_that_is_too_large_is_named_too(tmp_path, make_image, monkeypatch):
    (tmp_path / "labels").mkdir()
    make_image(tmp_path / "a.jpg", seed=1, size=SIZE)
    (tmp_path / "a.txt").write_text("0 0.5 0.5 0.5 0.5\n", encoding="utf-8")
    monkeypatch.setattr(yolo_format, "IMAGE_FILE_MAX", 3)
    assert scan_yolo(tmp_path).unreadable == ["a.txt"]


def test_label_files_with_no_image_next_to_them_are_counted(tmp_path):
    (tmp_path / "labels").mkdir()
    (tmp_path / "labels" / "a.txt").write_text("0 0.5 0.5 0.2 0.2", encoding="utf-8")
    (tmp_path / "labels" / "b.txt").write_text("", encoding="utf-8")
    (tmp_path / "classes.txt").write_text("Crack", encoding="utf-8")
    (tmp_path / "README.txt").write_text("About this dataset", encoding="utf-8")
    (tmp_path / "README.roboflow.txt").write_text("Exported from Roboflow", encoding="utf-8")
    scan = scan_yolo(tmp_path)
    assert scan.images == [] and scan.orphans == 2  # the names file and the READMEs are not labels


def test_a_line_is_a_polygon_a_box_or_invalid():
    made = parse_seg_line("1 0.1 0.1 0.5 0.1 0.5 0.5", ["Cell", "Dust"], 3)
    assert made.name == "Dust" and made.kind == RINGS and made.order == (3.0,)
    assert made.data == (((0.1, 0.1), (0.5, 0.1), (0.5, 0.5)),)
    assert parse_seg_line("7 0.1 0.1 0.5 0.1 0.5 0.5", ["Cell"], 0).name == "7"
    assert parse_seg_line("0 0.5 0.5 0.2 0.2", [], 0) == SHAPE_KIND
    assert parse_seg_line("0 0.5 0.5 0.2 0.2 0.9", [], 0) == SHAPE_KIND
    assert parse_seg_line("x 0.1 0.1 0.5 0.1 0.5 0.5", [], 0) == SHAPE_INVALID
    assert parse_seg_line("\u00b2 0.1 0.1 0.5 0.1 0.5 0.5", [], 0) == SHAPE_INVALID
    assert parse_seg_line("\u00b2 0.5 0.5 0.2 0.2", [], 0) == SHAPE_INVALID
    assert parse_seg_line("0 0.1 0.1 0.5 0.1 0.5 0.5 0.7", [], 0) == SHAPE_INVALID
    assert parse_seg_line("0 0.1 0.1 0.5 0.1 0.5 y", [], 0) == SHAPE_INVALID


def test_a_folder_gives_the_images_with_a_label_file(tmp_path, make_image):
    root = tmp_path / "set"
    for number, name in enumerate("abc"):
        make_image(root / "images" / f"{name}.jpg", seed=number, size=SIZE)
    (root / "labels").mkdir()
    (root / "labels" / "a.txt").write_text("0 0.1 0.1 0.5 0.1 0.5 0.5\n0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    (root / "labels" / "b.txt").write_text("", encoding="utf-8")
    (root / "labels" / "z.txt").write_text("", encoding="utf-8")
    (root / "classes.txt").write_text("Cell\n", encoding="utf-8")
    scan = scan_yolo_shapes(root)
    assert scan.format == "yolo" and scan.names == ["Cell"] and scan.orphans == 1
    assert (scan.unlisted, scan.background) == (0, 1)
    a, b, c = scan.images
    assert [shape.name for shape in a.shapes] == ["Cell"] and a.refused == [SHAPE_KIND]
    assert b.shapes == [] and b.size == SIZE
    assert c.shapes == [] and c.size == SIZE  # no label file: a background image


def test_a_polygon_label_file_that_is_not_text_is_named_and_the_folder_is_still_read(tmp_path, make_image):
    for name in ("a", "b"):
        make_image(tmp_path / f"{name}.jpg", seed=1, size=SIZE)
    (tmp_path / "a.txt").write_bytes(b"\xff\xfe\x00bad")
    (tmp_path / "b.txt").write_text("0 0.1 0.1 0.5 0.1 0.5 0.5\n", encoding="utf-8")
    scan = scan_yolo_shapes(tmp_path)
    assert scan.unreadable == ["a.txt"]
    a, b = scan.images
    assert (a.shapes, a.refused) == ([], [SHAPE_INVALID])
    assert len(b.shapes) == 1


def test_a_labels_folder_of_boxes_reads_the_images_of_the_images_folder(tmp_path, make_image):
    images, labels = tmp_path / "flat" / "images", tmp_path / "flat" / "labels"
    for number, name in enumerate("ab"):
        make_image(images / f"{name}.jpg", seed=number, size=SIZE)
    labels.mkdir()
    (labels / "a.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    (labels / "z.txt").write_text("", encoding="utf-8")
    for scan in (scan_yolo(labels), scan_yolo(labels, images_folder=images)):  # the mirror, or as told
        assert [item.candidate.name for item in scan.images] == ["a.jpg", "b.jpg"]
        assert (scan.background, scan.orphans, len(scan.images[0].boxes)) == (1, 1, 1)


def test_a_labels_folder_reads_the_images_of_the_images_folder(tmp_path, make_image):
    images, labels = tmp_path / "flat" / "images", tmp_path / "flat" / "labels"
    for number, name in enumerate("ab"):
        make_image(images / f"{name}.jpg", seed=number, size=SIZE)
    labels.mkdir()
    (labels / "a.txt").write_text("0 0.1 0.1 0.5 0.1 0.5 0.5\n", encoding="utf-8")
    (labels / "z.txt").write_text("", encoding="utf-8")
    for scan in (scan_yolo_shapes(labels), scan_yolo_shapes(labels, images)):  # the mirror, or as told
        assert [item.candidate.name for item in scan.images] == ["a.jpg", "b.jpg"]
        assert (scan.unlisted, scan.background, scan.orphans, len(scan.images[0].shapes)) == (0, 1, 1, 1)


def test_one_split_of_images_or_labels_reads_the_other_and_the_names_of_the_dataset(tmp_path, make_image):
    dataset = tmp_path / "coco"
    make_image(dataset / "images" / "train" / "a.jpg", seed=1, size=SIZE)
    (dataset / "labels" / "train").mkdir(parents=True)
    (dataset / "labels" / "train" / "a.txt").write_text("1 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    (dataset / "data.yaml").write_text("names: [cat, dog]\n", encoding="utf-8")
    for part in ("labels", "images"):
        scan = scan_yolo(dataset / part / "train")
        assert [item.candidate.name for item in scan.images] == ["a.jpg"]
        assert (scan.names, scan.images[0].boxes[0].name) == (["cat", "dog"], "dog")


def test_a_labels_folder_without_a_mirrored_images_folder_reads_only_itself(tmp_path, make_image):
    labels = tmp_path / "labels"
    make_image(labels / "a.jpg", seed=1, size=SIZE)
    (labels / "a.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    assert [item.candidate.name for item in scan_yolo(labels).images] == ["a.jpg"]


def test_the_source_numbers_are_kept_and_a_later_class_comes_after_the_names():
    classes = [
        ProjectClass("c001", "bowl", "#ff0000", "detection", source_number=3),
        ProjectClass("c002", "new", "#00ff00", "detection"),
        ProjectClass("c003", "twin", "#0000ff", "detection", source_number=3),
        ProjectClass("c004", "cup", "#00ffff", "detection", source_number=0),
    ]
    names = ["cup", "b", "c", "bowl"]
    assert yolo_numbers(classes, names) == [3, 4, 5, 0]
    assert yolo_classes(classes, names) == "cup\nb\nc\nbowl\nnew\ntwin\n"
    numbered = [ProjectClass("c001", "7", "#ff0000", "detection")]
    assert yolo_numbers(numbered, names) == [7] and yolo_classes(numbered, names).splitlines()[0] == "0"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("names: {}", None),
        ("names:\n  - a\n\n  # a remark\n  - b\nnc: 2", ["a", "b"]),
    ],
)
def test_an_empty_names_map_or_a_sequence_with_blank_lines_is_read(text, expected):
    assert parse_yaml_names(text) == expected


def test_a_names_file_that_cannot_be_read_or_is_empty_is_skipped(tmp_path):
    (tmp_path / "data.yaml").write_bytes(b"\xff\xfe\x00names")
    (tmp_path / "classes.txt").write_text("\n \n", encoding="utf-8")
    assert read_names([tmp_path]) == ([], None)
    (tmp_path / "obj.names").write_text("Crack\nFree\n", encoding="utf-8")
    (tmp_path / "classes.txt").unlink()
    names, source = read_names([tmp_path / "missing", tmp_path])
    assert names == ["Crack", "Free"] and source == str(tmp_path / "obj.names")


def test_a_polygon_with_a_word_for_a_number_or_an_unknown_class_is_refused_as_a_box():
    names = ["Crack", "Free"]
    assert parse_line("0 0.1 0.2 word 0.9 0.9 0.9 0.1 0.5", names, polygons_as_boxes=True) == "box_invalid"
    assert parse_line("5 0.1 0.2 0.9 0.2 0.9 0.8", names, polygons_as_boxes=True) == "box_category_unknown"


def test_an_image_whose_size_cannot_be_read_is_counted_and_left_out_of_the_shapes(tmp_path, make_image):
    make_image(tmp_path / "a.jpg", seed=1, size=SIZE)
    (tmp_path / "broken.jpg").write_bytes(b"not an image")
    (tmp_path / "a.txt").write_text("0 0.1 0.1 0.5 0.1 0.5 0.5\n", encoding="utf-8")
    scan = scan_yolo_shapes(tmp_path)
    assert scan.unlisted == 1 and [item.candidate.name for item in scan.images] == ["a.jpg"]
