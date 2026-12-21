"""Tests of ``data/formats/labelme.py``."""

import json

import pytest

from continuous_learning.core.errors_data import BoxFileNotReadable
from continuous_learning.data.formats.boxes import BoxImage
from continuous_learning.data.formats.labelme import (
    labelme_boxes_text,
    labelme_path,
    labelme_shapes_text,
    read_file,
    read_labelme,
    scan_labelme,
    scan_labelme_shapes,
)
from continuous_learning.data.formats.shapes import ShapeImage, ShapeItem
from continuous_learning.projects.project_models import ProjectClass

CLASSES = [
    ProjectClass("c001", "Crack", "#ff0000", "detection"),
    ProjectClass("c002", 'Say "hi"', "#00ff00", "detection"),
]


def test_a_box_is_a_rectangle_of_two_corners_in_pixels_with_no_image_data():
    image = BoxImage("a.jpg", 100, 50, [(0, (0.1, 0.2, 0.3, 0.4)), (1, (0.5, 0.5, 0.25, 0.5))], True, False)
    text = labelme_boxes_text(image, CLASSES)
    assert text is not None
    data = json.loads(text)
    assert data["imagePath"] == "../images/a.jpg" and data["imageData"] is None
    assert (data["imageWidth"], data["imageHeight"]) == (100, 50)
    first, second = data["shapes"]
    assert (first["label"], first["shape_type"], first["points"]) == (
        "Crack",
        "rectangle",
        [[10, 10], [40, 30]],
    )
    assert second["label"] == 'Say "hi"' and second["points"] == [[50, 25], [75, 50]]


def test_a_complete_image_with_nothing_has_an_empty_file_and_an_unlabelled_one_has_none():
    empty = labelme_boxes_text(BoxImage("b.jpg", 10, 10, [], True, True), CLASSES)
    assert empty is not None and json.loads(empty)["shapes"] == []
    assert labelme_boxes_text(BoxImage("c.jpg", 10, 10, [], False, False), CLASSES) is None
    assert labelme_path(BoxImage("a.b.jpg", 1, 1)).as_posix() == "annotations/a.b.json"


def test_a_polygon_with_a_hole_is_one_polygon_with_a_seam():
    outer = ((0.1, 0.1), (0.9, 0.1), (0.9, 0.9), (0.1, 0.9))
    hole = ((0.4, 0.4), (0.6, 0.4), (0.6, 0.6), (0.4, 0.6))
    image = ShapeImage("a.jpg", 100, 100, [ShapeItem(1, "polygon", outer, (hole,))], True, False)
    text = labelme_shapes_text(image, CLASSES)
    assert text is not None
    (shape,) = json.loads(text)["shapes"]
    assert shape["shape_type"] == "polygon" and shape["label"] == 'Say "hi"'
    assert len(shape["points"]) == len(outer) + len(hole) + 2  # the seam goes and comes back
    assert labelme_shapes_text(ShapeImage("c.jpg", 10, 10, [], False, False), CLASSES) is None


def test_flags_are_written_in_the_flags_object_of_the_shape():
    image = BoxImage(
        "a.jpg",
        100,
        50,
        [(0, (0.1, 0.2, 0.3, 0.4)), (1, (0.5, 0.5, 0.25, 0.5))],
        True,
        False,
        [frozenset({"occluded"}), frozenset()],
    )
    first, second = json.loads(labelme_boxes_text(image, CLASSES) or "")["shapes"]
    assert first["flags"] == {"occluded": True} and second["flags"] == {}
    shaped = ShapeImage(
        "a.jpg",
        100,
        50,
        [ShapeItem(0, "polygon", ((0.1, 0.1), (0.5, 0.1), (0.3, 0.6)), flags=frozenset({"difficult"}))],
    )
    assert json.loads(labelme_shapes_text(shaped, CLASSES) or "")["shapes"][0]["flags"] == {"difficult": True}


SIZE = (100, 50)


def test_a_file_gives_its_image_path_and_its_shapes_with_the_type_a_polygon_by_default(tmp_path):
    path = tmp_path / "a.json"
    shapes = [
        {"label": " Crack ", "points": [[1, 2], [3, 4]], "shape_type": "Rectangle"},
        {"label": "Free", "points": [[1, 2], [3, 4], [5, 1]]},
        {"label": "Bad", "points": [[1, "x"]], "shape_type": "point"},
        {"label": "Bad", "points": [[1, float("inf")]], "shape_type": "point"},
        {"label": 5, "points": [[1, 2, 3]], "shape_type": "point"},
    ]
    path.write_text(json.dumps({"imagePath": " a.jpg ", "shapes": shapes}), encoding="utf-8")
    named, found = read_file(path)
    assert named == "a.jpg"
    assert [(item.label, item.kind, item.points) for item in found] == [
        ("Crack", "rectangle", ((1.0, 2.0), (3.0, 4.0))),
        ("Free", "polygon", ((1.0, 2.0), (3.0, 4.0), (5.0, 1.0))),
        ("Bad", "point", None),
        ("Bad", "point", None),
        ("", "point", None),
    ]


@pytest.mark.parametrize("text", ["{", "[]", '{"shapes": 3}', "{}", "ÿ"])
def test_a_file_that_is_not_labelme_is_refused(tmp_path, text):
    path = tmp_path / "a.json"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(BoxFileNotReadable):
        read_file(path)


def test_two_files_of_one_image_are_joined_and_the_missing_and_ambiguous_are_named(tmp_path, make_image):
    make_image(tmp_path / "a.jpg", seed=1, size=SIZE)
    for name in ("one", "two"):
        data = {"imagePath": "a.jpg", "shapes": [{"label": name, "points": [[1, 1], [2, 2]]}]}
        (tmp_path / f"{name}.json").write_text(json.dumps(data), encoding="utf-8")
    (tmp_path / "gone.json").write_text(json.dumps({"imagePath": "gone.jpg", "shapes": []}), encoding="utf-8")
    source = read_labelme(tmp_path)
    assert len(source.images) == 1 and [item.label for item in source.images[0].shapes] == ["one", "two"]
    assert source.images[0].size == SIZE and source.missing == ["gone.jpg"] and source.ambiguous == []


def test_the_manifest_of_an_export_of_this_app_is_not_listed_as_an_unreadable_file(tmp_path, make_image):
    make_image(tmp_path / "a.jpg", seed=1, size=SIZE)
    (tmp_path / "a.json").write_text(json.dumps({"imagePath": "a.jpg", "shapes": []}), encoding="utf-8")
    (tmp_path / "manifest.json").write_text(json.dumps({"format_version": 1, "files": []}), encoding="utf-8")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "manifest.json").write_text("{}", encoding="utf-8")
    source = read_labelme(tmp_path)
    assert source.unreadable == ["sub/manifest.json"]  # only the one at the top is the app's own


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


@pytest.fixture
def shape_folder(tmp_path, make_image):
    make_image(tmp_path / "a.jpg", seed=1, size=SIZE)
    make_image(tmp_path / "b.jpg", seed=2, size=SIZE)
    return tmp_path


def entry(label, points, kind="polygon"):
    return {"label": label, "points": points, "shape_type": kind}


def test_polygons_are_read_in_order_and_the_other_shapes_are_refused(shape_folder):
    shapes = [
        entry("Cell", [[10, 5], [30, 5], [30, 25]]),
        entry("Cell", [[0, 0], [10, 10]], "rectangle"),
        entry("Cell", [[5, 5], [9, 9]], "circle"),
        entry("Cell", [[5, 5], [9, 9]], "line"),
        entry("Cell", [[5, 5]], "point"),
        entry("Cell", [[1, 1], [2, 2]]),  # two points
        entry("", [[1, 1], [9, 1], [5, 8]]),
        entry("Dust", [[50, 10], [80, 10], [80, 30], [50, 30]]),
    ]
    (shape_folder / "a.json").write_text(
        json.dumps({"imagePath": "a.jpg", "shapes": shapes}), encoding="utf-8"
    )
    (shape_folder / "b.json").write_text(json.dumps({"imagePath": "b.jpg", "shapes": []}), encoding="utf-8")
    (shape_folder / "gone.json").write_text(
        json.dumps({"imagePath": "gone.jpg", "shapes": []}), encoding="utf-8"
    )
    scan = scan_labelme_shapes(shape_folder)
    assert scan.format == "labelme" and scan.missing == ["gone.jpg"]
    first, second = scan.images
    assert [item.name for item in first.shapes] == ["Cell", "Dust"]
    assert first.shapes[0].data == (((0.1, 0.1), (0.3, 0.1), (0.3, 0.5)),)  # relative to the image
    assert first.refused == ["shape_kind"] * 4 + ["shape_invalid"] * 2
    assert second.shapes == []


def test_one_file_is_a_source_and_a_bad_one_is_refused(shape_folder):
    path = shape_folder / "a.json"
    path.write_text(json.dumps({"imagePath": "a.jpg", "shapes": []}), encoding="utf-8")
    assert len(scan_labelme_shapes(path).images) == 1
    path.write_text("[]", encoding="utf-8")
    with pytest.raises(BoxFileNotReadable):
        scan_labelme_shapes(path)


def test_the_flags_of_a_polygon_come_from_the_flags_object_of_the_shape(shape_folder):
    marked = {**entry("Cell", [[10, 5], [30, 5], [30, 25]]), "flags": {"truncated": True}}
    (shape_folder / "a.json").write_text(
        json.dumps({"imagePath": "a.jpg", "imageData": None, "shapes": [marked]}), encoding="utf-8"
    )
    scan = scan_labelme_shapes(shape_folder)
    assert scan.images[0].shapes[0].flags == {"truncated"}
