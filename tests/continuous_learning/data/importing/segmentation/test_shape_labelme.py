import json

import pytest

from continuous_learning.core.errors_data import BoxFileNotReadable
from continuous_learning.data.importing.segmentation.shape_labelme import scan_labelme_shapes

SIZE = (100, 50)


@pytest.fixture
def folder(tmp_path, make_image):
    make_image(tmp_path / "a.jpg", seed=1, size=SIZE)
    make_image(tmp_path / "b.jpg", seed=2, size=SIZE)
    return tmp_path


def entry(label, points, kind="polygon"):
    return {"label": label, "points": points, "shape_type": kind}


def test_polygons_are_read_in_order_and_the_other_shapes_are_refused(folder):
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
    (folder / "a.json").write_text(json.dumps({"imagePath": "a.jpg", "shapes": shapes}), encoding="utf-8")
    (folder / "b.json").write_text(json.dumps({"imagePath": "b.jpg", "shapes": []}), encoding="utf-8")
    (folder / "gone.json").write_text(json.dumps({"imagePath": "gone.jpg", "shapes": []}), encoding="utf-8")
    scan = scan_labelme_shapes(folder)
    assert scan.format == "labelme" and scan.missing == ["gone.jpg"]
    first, second = scan.images
    assert [item.name for item in first.shapes] == ["Cell", "Dust"]
    assert first.shapes[0].data == (((0.1, 0.1), (0.3, 0.1), (0.3, 0.5)),)  # relative to the image
    assert first.refused == ["shape_kind"] * 4 + ["shape_invalid"] * 2
    assert second.shapes == []


def test_one_file_is_a_source_and_a_bad_one_is_refused(folder):
    path = folder / "a.json"
    path.write_text(json.dumps({"imagePath": "a.jpg", "shapes": []}), encoding="utf-8")
    assert len(scan_labelme_shapes(path).images) == 1
    path.write_text("[]", encoding="utf-8")
    with pytest.raises(BoxFileNotReadable):
        scan_labelme_shapes(path)


def test_the_flags_of_a_polygon_come_from_the_flags_object_of_the_shape(folder):
    marked = {**entry("Cell", [[10, 5], [30, 5], [30, 25]]), "flags": {"truncated": True}}
    (folder / "a.json").write_text(
        json.dumps({"imagePath": "a.jpg", "imageData": None, "shapes": [marked]}), encoding="utf-8"
    )
    scan = scan_labelme_shapes(folder)
    assert scan.images[0].shapes[0].flags == {"truncated"}
