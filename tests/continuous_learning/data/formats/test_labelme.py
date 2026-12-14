import json

from continuous_learning.data.formats.boxes import BoxImage
from continuous_learning.data.formats.labelme import labelme_boxes_text, labelme_path, labelme_shapes_text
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
