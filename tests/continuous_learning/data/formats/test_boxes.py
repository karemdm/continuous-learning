import json
from xml.etree import ElementTree

from continuous_learning.data.formats.boxes import BoxImage, label_path, number, pixels
from continuous_learning.data.formats.coco import coco_boxes_text
from continuous_learning.data.formats.cvat import cvat_boxes_text
from continuous_learning.data.formats.yolo import (
    yaml_text,
    yolo_boxes_label,
    yolo_classes,
    yolo_line,
    yolo_split_yaml,
    yolo_yaml,
)
from continuous_learning.projects.project_models import ProjectClass

CLASSES = [
    ProjectClass("c001", "Crack", "#ff0000", "detection"),
    ProjectClass("c002", 'Say "hi"', "#00ff00", "detection"),
]
IMAGES = [
    BoxImage("a.jpg", 100, 50, [(0, (0.1, 0.2, 0.3, 0.4)), (1, (0.5, 0.5, 0.25, 0.5))], True, False),
    BoxImage("b.jpg", 100, 50, [], True, True),
    BoxImage("c.jpg", 100, 50, [], False, False),
]


def test_numbers_have_no_trailing_zeros_or_exponents():
    assert number(0.25, 6) == "0.25" and number(3.0, 6) == "3" and number(0.0000004, 6) == "0"
    assert number(-0.0000001, 6) == "0" and number(12.3456789, 6) == "12.345679"
    assert pixels(12.34567891) == 12.345679


def test_coco_lists_every_labeled_image_with_pixel_boxes_and_the_classes_from_one():
    data = json.loads(coco_boxes_text(IMAGES, CLASSES, "Tiles"))
    assert [item["file_name"] for item in data["images"]] == ["a.jpg", "b.jpg"]  # c.jpg is still to label
    assert data["images"][0]["complete"] is False and "complete" not in data["images"][1]  # a.jpg in progress
    assert data["categories"] == [{"id": 1, "name": "Crack"}, {"id": 2, "name": 'Say "hi"'}]
    first, second = data["annotations"]
    assert first["bbox"] == [10.0, 10.0, 30.0, 20.0] and first["category_id"] == 1 and first["area"] == 600.0
    assert (
        second["bbox"] == [50.0, 25.0, 25.0, 25.0] and second["category_id"] == 2 and second["iscrowd"] == 0
    )
    assert (first["id"], second["id"], first["image_id"]) == (1, 2, 1) and data["info"] == {
        "description": "Tiles"
    }


def test_yolo_writes_relative_centres_and_an_empty_file_only_for_a_complete_image():
    assert yolo_line(1, (0.1, 0.2, 0.3, 0.4)) == "1 0.25 0.4 0.3 0.4"
    assert yolo_boxes_label(IMAGES[0]) == "0 0.25 0.4 0.3 0.4\n1 0.625 0.75 0.25 0.5\n"
    assert yolo_boxes_label(IMAGES[1]) == ""  # complete: nothing here
    assert yolo_boxes_label(IMAGES[2]) is None  # nobody labelled it
    assert label_path(IMAGES[0]).as_posix() == "labels/a.txt"
    assert yolo_classes(CLASSES) == 'Crack\nSay "hi"\n'
    assert (
        yolo_yaml(CLASSES)
        == 'path: .\ntrain: images\nval: images\nnames:\n  0: "Crack"\n  1: "Say \\"hi\\""\n'
    )
    assert yaml_text("a\\b") == '"a\\\\b"'


def test_the_yaml_of_a_split_points_each_part_at_its_images():
    assert yolo_split_yaml(CLASSES[:1], ["train", "val"]) == (
        'path: .\ntrain: train/images\nval: val/images\nnames:\n  0: "Crack"\n'
    )


def test_cvat_writes_the_labels_and_the_boxes_in_pixels_of_the_labeled_images():
    text = cvat_boxes_text(IMAGES, CLASSES, "Tiles", "2026-12-01T10:00:00+00:00")
    assert text.startswith('<?xml version="1.0" encoding="utf-8"?>\n<annotations>')
    root = ElementTree.fromstring(text)
    assert [item.text for item in root.findall("./meta/task/labels/label/name")] == ["Crack", 'Say "hi"']
    assert root.find("./meta/task/size").text == "2"
    pictures = root.findall("image")
    assert [item.attrib["name"] for item in pictures] == ["a.jpg", "b.jpg"]  # c.jpg is still to label
    boxes = pictures[0].findall("box")
    assert (
        boxes[0].attrib["label"] == "Crack"
        and boxes[0].attrib["xtl"] == "10"
        and boxes[0].attrib["xbr"] == "40"
    )
    assert boxes[1].attrib["ytl"] == "25" and boxes[1].attrib["ybr"] == "50"
    assert pictures[1].findall("box") == [] and pictures[1].attrib["width"] == "100"


def test_flags_go_to_coco_as_attributes_and_to_cvat_as_occluded_and_attributes():
    image = BoxImage(
        "a.jpg",
        100,
        50,
        [(0, (0.1, 0.2, 0.3, 0.4)), (1, (0.5, 0.5, 0.25, 0.5))],
        True,
        False,
        [frozenset({"occluded", "difficult"}), frozenset()],
    )
    first, second = json.loads(coco_boxes_text([image], CLASSES, "Tiles"))["annotations"]
    assert first["attributes"] == {"occluded": True, "difficult": True} and first["iscrowd"] == 0
    assert "attributes" not in second
    boxes = ElementTree.fromstring(
        cvat_boxes_text([image], CLASSES, "Tiles", "2026-12-01T10:00:00+00:00")
    ).findall("image/box")
    assert [box.get("occluded") for box in boxes] == ["1", "0"]
    assert [(item.get("name"), item.text) for item in boxes[0].findall("attribute")] == [
        ("difficult", "true")
    ]
    assert boxes[1].findall("attribute") == []
