import json

from continuous_learning.data.importing.segmentation.shape_coco import coco_shape, scan_coco_shapes
from continuous_learning.data.importing.segmentation.shape_scan import (
    COCO_RLE,
    RINGS,
    SHAPE_INVALID,
    SHAPE_KIND,
)

SIZE = (100, 50)
SQUARE = [10, 10, 30, 10, 30, 30, 10, 30]


def test_one_annotation_becomes_rings_a_run_length_or_a_reason():
    made = coco_shape({"id": 4, "segmentation": [SQUARE, [50, 0, 60, 0, 60, 10]]}, "Cell", SIZE, 0)
    assert made.kind == RINGS and len(made.data) == 2 and made.data[0][1] == (0.3, 0.2)
    assert made.order == (4.0, 0.0) and not made.crowd
    rle = {"size": [50, 100], "counts": "abc"}
    crowd = coco_shape({"segmentation": rle, "iscrowd": 1}, "Cell", SIZE, 7)
    assert crowd.kind == COCO_RLE and crowd.crowd and crowd.order == (7.0, 7.0)
    assert coco_shape({"bbox": [0, 0, 1, 1]}, "Cell", SIZE, 0) == SHAPE_KIND
    assert coco_shape({"segmentation": []}, "Cell", SIZE, 0) == SHAPE_KIND
    assert coco_shape({"segmentation": [[1, 2, 3]]}, "Cell", SIZE, 0) == SHAPE_INVALID
    assert coco_shape({"segmentation": ["x"]}, "Cell", SIZE, 0) == SHAPE_INVALID
    assert coco_shape({"segmentation": {"counts": 3, "size": [1, 1]}}, "Cell", SIZE, 0) == SHAPE_INVALID
    assert coco_shape({"segmentation": "x"}, "Cell", SIZE, 0) == SHAPE_INVALID


def test_a_coco_file_gives_the_shapes_of_each_image_by_annotation_id(tmp_path, make_image):
    make_image(tmp_path / "images" / "a.jpg", size=SIZE)
    data = {
        "images": [
            {"id": 1, "file_name": "a.jpg"},
            {"id": 2, "file_name": "gone.jpg"},
            {"file_name": "x"},
            3,
        ],
        "annotations": [
            {"id": 9, "image_id": 1, "category_id": 2, "segmentation": [SQUARE]},
            {"id": 3, "image_id": 1, "category_id": 1, "segmentation": [SQUARE]},
            {"id": 5, "image_id": 1, "category_id": 1, "bbox": [0, 0, 1, 1]},
            {"id": 6, "image_id": 2, "category_id": 1, "segmentation": [SQUARE]},
            {"id": 7, "image_id": 1, "category_id": 8, "segmentation": [SQUARE]},
            "junk",
        ],
        "categories": [{"id": 1, "name": "Cell"}, {"id": 2, "name": "Dust"}],
    }
    path = tmp_path / "ann.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    scan = scan_coco_shapes(path)
    assert scan.format == "coco" and scan.names == ["Cell", "Dust"] and scan.missing == ["gone.jpg"]
    (entry,) = scan.images
    assert [shape.name for shape in entry.shapes] == ["Cell", "8", "Dust"]  # ordered by id 3, 7, 9
    assert entry.refused == [SHAPE_KIND] and entry.size == SIZE


def test_the_images_are_found_in_an_images_folder_beside_the_annotations_folder(tmp_path, make_image):
    make_image(tmp_path / "images" / "a.jpg", size=SIZE)
    (tmp_path / "annotations").mkdir()
    data = {
        "images": [{"id": 1, "file_name": "a.jpg"}],
        "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "segmentation": [SQUARE]}],
        "categories": [{"id": 1, "name": "Cell"}],
    }
    path = tmp_path / "annotations" / "ann.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    scan = scan_coco_shapes(path)
    found = [entry.candidate.path for entry in scan.images]
    assert scan.missing == [] and found == [tmp_path / "images" / "a.jpg"]


def test_a_polygon_annotation_keeps_the_flags_it_says_are_on():
    plain = coco_shape({"segmentation": [SQUARE]}, "Cell", SIZE, 0)
    marked = coco_shape(
        {"segmentation": [SQUARE], "attributes": {"occluded": True}, "difficult": 1}, "Cell", SIZE, 0
    )
    assert plain.flags == frozenset() and marked.flags == {"occluded", "difficult"}
