import json

import pytest

from continuous_learning.core.errors_data import BoxFileNotReadable
from continuous_learning.data.importing.detection.box_coco import scan_coco
from continuous_learning.data.importing.detection.box_scan import RawBox

SIZE = (100, 50)


def write_coco(path, images, annotations, categories=None):
    data = {
        "images": images,
        "annotations": annotations,
        "categories": categories
        if categories is not None
        else [{"id": 1, "name": "Crack"}, {"id": 2, "name": "Free"}],
    }
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


@pytest.fixture
def folder(tmp_path, make_image):
    for number, name in enumerate(("a.jpg", "b.jpg", "c.jpg"), start=1):
        make_image(tmp_path / name, seed=number, size=SIZE)
    return tmp_path


def test_a_coco_file_gives_relative_boxes_with_the_name_of_the_category(folder):
    file = write_coco(
        folder / "annotations.json",
        [{"id": 7, "file_name": "a.jpg", "width": 1, "height": 1}, {"id": 8, "file_name": "c.jpg"}],
        [
            {"id": 1, "image_id": 7, "category_id": 1, "bbox": [10, 5, 20, 10]},
            {"id": 2, "image_id": 7, "category_id": 2, "bbox": [50, 10, 30, 20]},
        ],
    )
    scan = scan_coco(file)
    assert scan.format == "coco" and scan.names == ["Crack", "Free"] and scan.missing == []
    first, second = scan.images
    assert first.candidate.name == "a.jpg"
    assert first.boxes == [RawBox("Crack", (0.1, 0.1, 0.2, 0.2)), RawBox("Free", (0.5, 0.2, 0.3, 0.4))]
    assert second.boxes == []  # listed with no annotation


def test_what_is_not_a_box_is_refused_with_its_reason(folder):
    file = write_coco(
        folder / "annotations.json",
        [{"id": 1, "file_name": "a.jpg"}],
        [
            {"image_id": 1, "category_id": 1, "segmentation": [[0, 0, 5, 5, 0, 5]]},
            {"image_id": 1, "category_id": 1, "bbox": [0, 0, "x", 10]},
            {"image_id": 1, "category_id": 1, "bbox": [0, 0, 10]},
            {"image_id": 1, "category_id": 1, "bbox": [0, 0, True, 10]},
            {
                "image_id": 1,
                "category_id": 9,
                "bbox": [0, 0, 10, 10],
            },  # no such category: refused, no class is made
            {"image_id": 99, "category_id": 1, "bbox": [0, 0, 10, 10]},  # an image the file does not list
            {"image_id": [1], "category_id": [1], "bbox": [0, 0, 10, 10]},
            "junk",
        ],
    )
    scan = scan_coco(file)
    (entry,) = scan.images
    assert entry.refused == [
        "box_shape",
        "box_invalid",
        "box_invalid",
        "box_invalid",
        "box_category_unknown",
    ]
    assert entry.boxes == []
    assert scan.unlisted_boxes == 2  # image 99 and the id that is not a number


def test_a_file_with_no_categories_names_a_class_by_its_id(folder):
    file = write_coco(
        folder / "annotations.json",
        [{"id": 1, "file_name": "a.jpg"}, {"id": 2, "file_name": "nothere.jpg"}],
        [
            {"image_id": 1, "category_id": 9, "bbox": [0, 0, 10, 10]},
            {"image_id": 2, "category_id": 9, "bbox": [0, 0, 10, 10]},  # the image is listed but not found
        ],
        categories=[],
    )
    scan = scan_coco(file)
    assert [box.name for box in scan.images[0].boxes] == ["9"] and scan.images[0].refused == []
    assert scan.unlisted_boxes == 0 and scan.missing == ["nothere.jpg"]


def test_images_that_are_not_found_are_listed_and_the_images_folder_is_used(tmp_path, make_image):
    make_image(tmp_path / "pictures" / "a.jpg", seed=1, size=SIZE)
    (tmp_path / "broken.jpg").write_text("no image", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("text", encoding="utf-8")
    file = write_coco(
        tmp_path / "set.json",
        [
            {"id": 1, "file_name": "a.jpg"},
            {"id": 2, "file_name": "gone.jpg"},
            {"id": 3, "file_name": "broken.jpg"},
            {"id": 4, "file_name": "notes.txt"},
            {"id": [5], "file_name": "x.jpg"},
            {"id": 6, "file_name": 6},
            7,
        ],
        [],
    )
    scan = scan_coco(file, tmp_path / "pictures")
    assert [entry.candidate.name for entry in scan.images] == ["a.jpg"]
    assert scan.missing == ["gone.jpg", "broken.jpg", "notes.txt"]


def test_an_image_listed_twice_keeps_all_its_boxes(folder):
    file = write_coco(
        folder / "annotations.json",
        [{"id": 1, "file_name": "a.jpg"}, {"id": 2, "file_name": "a.jpg"}],
        [
            {"image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 10]},
            {"image_id": 2, "category_id": 1, "bbox": [20, 20, 10, 10]},
        ],
    )
    (entry,) = scan_coco(file).images
    assert len(entry.boxes) == 2


@pytest.mark.parametrize(
    "text", ["not json", "[]", '{"annotations": []}', '{"images": [], "annotations": 3}']
)
def test_a_file_that_is_not_coco_is_not_readable(tmp_path, text):
    file = tmp_path / "x.json"
    file.write_text(text, encoding="utf-8")
    with pytest.raises(BoxFileNotReadable):
        scan_coco(file)


def test_a_file_that_is_not_text_is_not_readable(tmp_path):
    file = tmp_path / "x.json"
    file.write_bytes(b"\xff\xfe\x00bad")
    with pytest.raises(BoxFileNotReadable):
        scan_coco(file)
    with pytest.raises(BoxFileNotReadable):
        scan_coco(tmp_path / "missing.json")


def test_a_category_without_a_name_is_named_by_its_id(folder):
    file = write_coco(
        folder / "annotations.json",
        [{"id": 1, "file_name": "a.jpg"}],
        [{"image_id": 1, "category_id": 5, "bbox": [0, 0, 10, 10]}],
        [{"id": 5}, {"name": "no id"}],
    )
    assert scan_coco(file).images[0].boxes[0].name == "5"


def test_a_name_that_matches_two_files_is_ambiguous_not_missing(tmp_path, make_image):
    make_image(tmp_path / "one" / "same.jpg", seed=1, size=SIZE)
    make_image(tmp_path / "two" / "same.jpg", seed=2, size=SIZE)
    images = [{"id": 1, "file_name": "same.jpg"}, {"id": 2, "file_name": "gone.jpg"}]
    scan = scan_coco(write_coco(tmp_path / "a.json", images, []))
    assert (scan.ambiguous, scan.missing, scan.images) == (["same.jpg"], ["gone.jpg"], [])
    pinned = scan_coco(write_coco(tmp_path / "b.json", images[:1], []), tmp_path / "one")
    assert pinned.ambiguous == [] and len(pinned.images) == 1  # the image folder picks the one


def test_iscrowd_is_a_difficult_flag_and_occluded_truncated_difficult_are_read_from_the_annotation(folder):
    file = write_coco(
        folder / "annotations.json",
        [{"id": 1, "file_name": "a.jpg"}],
        [
            {"image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 10], "iscrowd": 1},
            {"image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 10], "attributes": {"occluded": True}},
            {"image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 10], "truncated": 1, "difficult": "false"},
            {"image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 10], "iscrowd": 0},
        ],
    )
    scan = scan_coco(file)
    assert scan.images[0].refused == []
    assert [box.flags for box in scan.images[0].boxes] == [{"difficult"}, {"occluded"}, {"truncated"}, set()]
    assert scan.flags == {"occluded": 1, "truncated": 1, "difficult": 1}
