import json

import pytest

from continuous_learning.core.errors_data import BoxFileNotReadable
from continuous_learning.data.importing.detection.labelme_read import read_file, read_labelme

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
