import pytest

from continuous_learning.core.errors import BoxFileNotReadable
from continuous_learning.data.importing import box_yolo
from continuous_learning.data.importing.box_scan import RawBox
from continuous_learning.data.importing.box_yolo import label_path, parse_line, parse_yaml_names, scan_yolo

SIZE = (100, 50)


def test_the_names_of_a_yaml_come_from_a_list_or_a_map():
    assert parse_yaml_names("path: x\nnames: ['Crack', \"Free\", Blow]\nnc: 3") == ["Crack", "Free", "Blow"]
    assert parse_yaml_names("names:\n  - Crack\n  - 'Free'  # comment\nnc: 2") == ["Crack", "Free"]
    assert parse_yaml_names("names:\n  0: Crack\n  2: Blow\n") == ["Crack", "1", "Blow"]
    assert parse_yaml_names("names:\n") is None
    assert parse_yaml_names("train: x") is None
    assert parse_yaml_names("names: []") is None


def test_a_line_is_a_box_a_box_with_confidence_a_polygon_or_wrong():
    names = ["Crack", "Free"]
    assert parse_line("1 0.5 0.5 0.2 0.4", names) == RawBox("Free", (0.4, 0.3, 0.2, 0.4))
    assert parse_line("0 0.5 0.5 0.2 0.4 0.93", names) == RawBox("Crack", (0.4, 0.3, 0.2, 0.4))
    assert parse_line("5 0.5 0.5 0.2 0.4", names).name == "5"  # no name for the number: the number
    assert parse_line("0 0.1 0.1 0.9 0.1 0.9 0.9 0.1 0.9", names) == "box_shape"
    for line in (
        "0 0.5 0.5 0.2",
        "x 0.5 0.5 0.2 0.4",
        "0 a 0.5 0.2 0.4",
        "0 nan 0.5 0.2 0.4",
        "-1 0.5 0.5 0.2 0.4",
    ):
        assert parse_line(line, names) == "box_invalid"


def test_the_label_is_next_to_the_image_or_in_the_mirrored_labels_folder(tmp_path):
    root = tmp_path / "set"
    assert label_path(root / "a.jpg", root) == [root / "a.txt"]
    assert label_path(root / "images" / "train" / "a.jpg", root) == [
        root / "images" / "train" / "a.txt",
        root / "labels" / "train" / "a.txt",
    ]
    images = tmp_path / "images"
    assert label_path(images / "sub" / "a.jpg", images)[1] == tmp_path / "labels" / "sub" / "a.txt"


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
    assert scan.format == "yolo" and scan.names == ["Crack", "Free"] and scan.unlisted == 1
    assert scan.names_file == str(root / "classes.txt")
    a, b, c = scan.images
    assert [item.candidate.name for item in scan.images] == ["a.jpg", "b.jpg", "c.jpg"]
    assert [box.name for box in a.boxes] == ["Crack", "Free"] and not a.complete
    assert (b.boxes, b.complete) == ([], True)
    assert (c.boxes, c.complete, c.refused) == ([], False, ["box_shape", "box_invalid"])


def test_choosing_the_images_folder_finds_the_sibling_labels(tmp_path, make_image):
    root = tmp_path / "set"
    build(root, make_image)
    scan = scan_yolo(root / "images")
    assert [item.candidate.name for item in scan.images] == ["a.jpg", "b.jpg", "c.jpg"]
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


def test_a_label_file_that_is_not_text_is_not_readable(tmp_path, make_image):
    make_image(tmp_path / "a.jpg", seed=1, size=SIZE)
    (tmp_path / "a.txt").write_bytes(b"\xff\xfe\x00bad")
    with pytest.raises(BoxFileNotReadable):
        scan_yolo(tmp_path)


def test_a_label_file_that_is_too_large_is_refused(tmp_path, make_image, monkeypatch):
    make_image(tmp_path / "a.jpg", seed=1, size=SIZE)
    (tmp_path / "a.txt").write_text("0 0.5 0.5 0.5 0.5\n", encoding="utf-8")
    monkeypatch.setattr(box_yolo, "LABEL_MAX", 3)
    with pytest.raises(BoxFileNotReadable):
        scan_yolo(tmp_path)


def test_label_files_with_no_image_next_to_them_are_counted(tmp_path):
    (tmp_path / "labels").mkdir()
    (tmp_path / "labels" / "a.txt").write_text("0 0.5 0.5 0.2 0.2", encoding="utf-8")
    (tmp_path / "labels" / "b.txt").write_text("", encoding="utf-8")
    (tmp_path / "classes.txt").write_text("Crack", encoding="utf-8")
    scan = scan_yolo(tmp_path)
    assert scan.images == [] and scan.orphans == 2  # classes.txt is the names file, not a label
