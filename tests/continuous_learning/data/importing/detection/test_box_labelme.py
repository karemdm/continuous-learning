import json

import pytest

from continuous_learning.core.errors_data import BoxFileNotReadable
from continuous_learning.data.importing.detection.box_labelme import scan_labelme

SIZE = (100, 50)


def shape(label="Crack", points=((10, 5), (30, 15)), kind="rectangle"):
    return {"label": label, "points": [list(point) for point in points], "shape_type": kind}


def write_labelme(path, image_path, shapes, **extra):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"version": "5.5.0", "shapes": shapes, "imagePath": image_path, "imageData": None, **extra}
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


@pytest.fixture
def folder(tmp_path, make_image):
    for number, name in enumerate(("a.jpg", "b.jpg"), start=1):
        make_image(tmp_path / name, seed=number, size=SIZE)
    return tmp_path


def test_rectangles_are_boxes_and_every_other_shape_is_refused_with_its_reason(folder):
    write_labelme(
        folder / "a.json",
        "a.jpg",
        [
            shape(),
            shape("Free", ((80, 30), (50, 10))),  # the corners in any order
            shape("Crack", ((1, 1), (9, 1), (5, 8)), "polygon"),
            shape("Crack", ((5, 5), (9, 9)), "circle"),
            shape("Crack", ((5, 5), (9, 9)), "line"),
            shape("Crack", ((5, 5),), "point"),
            shape("Crack", ((5, 5), (9, 9), (7, 3)), "linestrip"),
            shape("", ((1, 1), (9, 9))),
            shape("Crack", ((1, 1),)),
            {"label": "Crack", "points": "x", "shape_type": "rectangle"},
            "not a shape",
        ],
        imageWidth=1,
        imageHeight=1,
    )
    write_labelme(folder / "b.json", "b.jpg", [])
    write_labelme(folder / "gone.json", "gone.jpg", [])
    scan = scan_labelme(folder)
    assert scan.format == "labelme" and scan.missing == ["gone.jpg"]
    first, second = scan.images
    assert [(box.name, box.bbox) for box in first.boxes] == [
        ("Crack", (0.1, 0.1, 0.2, 0.2)),  # the size is the one of the image, not the one in the file
        ("Free", (0.5, 0.2, 0.3, 0.4)),
    ]
    assert first.refused == ["box_shape"] * 5 + ["box_invalid"] * 3 + [
        "box_shape"
    ]  # the last one is not an object
    assert second.boxes == [] and second.refused == []


def test_a_shape_with_no_type_is_a_polygon_and_image_data_is_not_needed(folder):
    path = write_labelme(folder / "a.json", "a.jpg", [{"label": "Crack", "points": [[1, 1], [9, 1], [5, 8]]}])
    scan = scan_labelme(path)
    assert scan.images[0].refused == ["box_shape"] and scan.images[0].boxes == []
    data = json.loads(path.read_text(encoding="utf-8"))
    data["imageData"] = "!!! not base64 !!!"
    path.write_text(json.dumps(data), encoding="utf-8")
    assert len(scan_labelme(path).images) == 1


def test_the_image_is_found_by_a_windows_path_a_stem_or_the_images_folder(folder, tmp_path, make_image):
    write_labelme(folder / "a.json", "..\\photos\\a.jpg", [shape()])
    write_labelme(folder / "b.json", "", [shape()])
    assert [item.candidate.name for item in scan_labelme(folder).images] == ["a.jpg", "b.jpg"]
    make_image(tmp_path / "pictures" / "c.jpg", seed=3, size=SIZE)
    write_labelme(tmp_path / "json" / "c.json", "c.jpg", [shape()])
    assert scan_labelme(tmp_path / "json").missing == ["c.jpg"]
    assert scan_labelme(tmp_path / "json", tmp_path / "pictures").images[0].candidate.name == "c.jpg"


def test_a_file_that_is_not_labelme_is_named_in_a_folder_and_refused_alone(folder):
    write_labelme(folder / "a.json", "a.jpg", [shape()])
    (folder / "broken.json").write_text("{", encoding="utf-8")
    (folder / "coco.json").write_text('{"images": [], "annotations": []}', encoding="utf-8")
    scan = scan_labelme(folder)
    assert scan.unreadable == ["broken.json", "coco.json"] and len(scan.images) == 1
    for name in ("broken.json", "coco.json", "missing.json"):
        with pytest.raises(BoxFileNotReadable):
            scan_labelme(folder / name)


def test_the_flags_object_of_a_rectangle_gives_the_flags_of_the_box(folder):
    marked = {**shape(), "flags": {"occluded": True, "difficult": False, "truncated": True, "other": True}}
    write_labelme(folder / "a.json", "a.jpg", [marked, shape(), {**shape(), "flags": "junk"}])
    scan = scan_labelme(folder)
    assert [box.flags for box in scan.images[0].boxes] == [{"occluded", "truncated"}, set(), set()]
    assert scan.flags == {"occluded": 1, "truncated": 1}
