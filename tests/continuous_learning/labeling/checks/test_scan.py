import numpy as np

from continuous_learning.labeling.checks.issues import ISLANDS, TINY, Limits
from continuous_learning.labeling.checks.scan import image_issues, read_mask
from continuous_learning.labeling.shapes.mask_files import relative_path, write_mask
from continuous_learning.labeling.shapes.mask_pixels import encode_png, mask_name

LIMITS = Limits()


def test_every_kind_of_object_is_checked_and_a_mask_that_cannot_be_read_is_skipped():
    tiny_mask = np.zeros((20, 20), dtype=bool)
    objects = [
        {"id": "o1", "kind": "box", "class": "c001", "bbox": [0.3, 0.3, 0.001, 0.001]},
        {
            "id": "o2",
            "kind": "polygon",
            "class": "c001",
            "points": [[0.1, 0.1], [0.9, 0.9], [0.9, 0.1], [0.1, 0.9]],
        },
        {"id": "o3", "kind": "mask", "class": "c001", "png": "a"},
        {"id": "o4", "kind": "mask", "class": "c001", "png": "missing"},
    ]
    found = image_issues(objects, 20, 20, LIMITS, lambda item: tiny_mask if item["id"] == "o3" else None)
    assert [(item.object_id, item.kind) for item in found] == [
        ("o1", TINY),
        ("o2", "self_intersection"),
        ("o3", TINY),
    ]


def test_a_mask_is_read_from_its_file_and_anything_else_is_none(tmp_path):
    pixels = np.zeros((6, 8), dtype=bool)
    pixels[1:3, 2:5] = True
    name = mask_name("o1", pixels)
    write_mask(tmp_path, "img", name, encode_png(pixels))
    stored = relative_path("img", name)
    assert np.array_equal(read_mask(tmp_path, "img", 8, 6, {"png": stored}), pixels)
    assert read_mask(tmp_path, "img", 9, 6, {"png": stored}) is None  # not the size of the image
    assert read_mask(tmp_path, "img", 8, 6, {"png": relative_path("img", "gone.png")}) is None
    assert read_mask(tmp_path, "img", 8, 6, {"png": "../x.png"}) is None
    assert read_mask(tmp_path, "img", 8, 6, {}) is None
    (tmp_path / "masks" / "img" / "bad.png").write_bytes(b"not a png")
    assert read_mask(tmp_path, "img", 8, 6, {"png": relative_path("img", "bad.png")}) is None


def test_a_mask_in_many_bits_is_found_through_the_scan():
    pixels = np.zeros((60, 80), dtype=bool)
    pixels[5:30, 5:40] = True
    for number in range(6):
        pixels[40, 2 + 3 * number] = True
    found = image_issues([{"id": "o1", "kind": "mask"}], 80, 60, LIMITS, lambda item: pixels)
    assert [item.kind for item in found] == [ISLANDS]
