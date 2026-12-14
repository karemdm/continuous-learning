import io

import numpy as np
from PIL import Image

from continuous_learning.ml.segmentation.mask_data import (
    RASTER_FOLDER,
    rasterise,
    rasterised,
    reference_masks,
    trainable_masks,
)

TRIANGLE = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]


def line(image_id, objects, complete=True, absent=()):
    return {
        "image_id": image_id,
        "w": 8,
        "h": 6,
        "objects": objects,
        "absent": list(absent),
        "complete": complete,
    }


def polygon(class_id="c1"):
    return {"kind": "polygon", "class": class_id, "points": TRIANGLE, "holes": []}


def mask(class_id="c1"):
    return {"kind": "mask", "class": class_id, "png": "somewhere.png"}


def test_classes_with_too_few_objects_are_left_out_with_the_mark_of_their_image():
    view = [
        line("a", [polygon("c1"), mask("c1"), mask("c2")]),
        line("b", [polygon("c1")]),
        line("c", [mask("c2")], complete=False),
    ]
    support = trainable_masks(view, 3)
    assert support.classes == ["c1"]
    assert support.left_out == {"c2": 2}
    assert [item["image_id"] for item in support.lines] == ["a", "b"]
    assert support.lines[0]["complete"] is False  # an object of c2 would turn into background
    assert support.lines[1]["complete"] is True
    assert support.counts()["instances"] == 3


def test_polygons_become_mask_files_of_the_size_of_the_image_and_masks_stay(tmp_path):
    kept = line("b", [mask()])
    found = rasterise([line("a", [mask("c2"), polygon("c1")]), kept], tmp_path)
    assert found[1] is kept
    objects = found[0]["objects"]
    assert objects[0] == mask("c2")
    assert objects[1]["kind"] == "mask" and objects[1]["class"] == "c1"
    assert objects[1]["png"].startswith(str(tmp_path / RASTER_FOLDER / "a"))
    with Image.open(io.BytesIO(open(objects[1]["png"], "rb").read())) as image:
        pixels = np.array(image.convert("L")) > 0
    assert pixels.shape == (6, 8)
    assert pixels[0, 0] and not pixels[5, 7]  # the triangle covers the top left corner


def test_a_family_asks_for_masks_in_its_manifest():
    assert rasterised({"data": ["masks"], "rasterise": True})
    assert not rasterised({"data": ["masks"]})
    assert not rasterised({"rasterise": "yes"})


def test_a_reference_mask_is_difficult_when_its_line_says_so():
    line = {
        "w": 4,
        "h": 4,
        "objects": [
            {
                "kind": "polygon",
                "class": "c1",
                "points": [[0, 0], [1, 0], [0, 1]],
                "holes": [],
                "difficult": True,
            },
            {"kind": "polygon", "class": "c1", "points": [[0, 0], [1, 0], [0, 1]], "holes": []},
        ],
    }
    assert [item.difficult for item in reference_masks(line)] == [True, False]
