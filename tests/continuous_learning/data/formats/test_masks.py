"""Tests of ``data/formats/masks.py``."""

import json

import numpy as np
from PIL import Image

from continuous_learning.data.formats import masks as mask_format
from continuous_learning.data.formats.masks import (
    instance_shapes,
    is_smoothed,
    mask_counts,
    read_instances,
    scan_mask_folder,
    value_shapes,
)
from continuous_learning.data.formats.shape_scan import SHAPE_INVALID, VALUES

SIZE = (40, 30)


def write_mask(path, values):
    pixels = np.zeros((SIZE[1], SIZE[0]), dtype=np.uint8)
    for number, value in enumerate(values):
        pixels[2 + 8 * number : 8 + 8 * number, 2:20] = value
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixels).save(path)
    return path


def locked(path):
    raise OSError("locked")


def test_each_value_but_zero_is_a_region_named_by_the_names_file(tmp_path):
    path = write_mask(tmp_path / "m.png", [1, 2, 9])
    assert mask_counts(path) == {0: 1200 - 3 * 108, 1: 108, 2: 108, 9: 108}
    shapes = value_shapes(path, list(mask_counts(path)), ["background", "Cell", " "])
    assert [shape.name for shape in shapes] == ["Cell", "2", "9"]
    assert shapes[0].kind == VALUES and shapes[0].data == (path, (1,)) and shapes[2].order == (9.0,)


def test_a_folder_pairs_masks_with_images(tmp_path, make_image):
    root = tmp_path / "set"
    for number, name in enumerate("abcd"):
        make_image(root / "images" / f"{name}.jpg", seed=number, size=SIZE)
    write_mask(root / "masks" / "a.png", [1, 2])
    write_mask(root / "masks" / "b.png", [])
    write_mask(root / "images" / "c_mask.png", [255])
    (root / "masks" / "classes.txt").write_text("background\nCell\nDust\n", encoding="utf-8")
    scan = scan_mask_folder(root)
    assert scan.format == "masks" and scan.unlisted == 1 and scan.names_file.endswith("classes.txt")
    by_name = {entry.candidate.name: entry for entry in scan.images}
    assert sorted(by_name) == ["a.jpg", "b.jpg", "c.jpg"]
    assert [shape.name for shape in by_name["a.jpg"].shapes] == ["Cell", "Dust"]
    assert by_name["b.jpg"].shapes == [] and [shape.name for shape in by_name["c.jpg"].shapes] == ["255"]


def test_a_mask_that_cannot_be_read_refuses_its_image(tmp_path, make_image, monkeypatch):
    root = tmp_path / "set"
    make_image(root / "a.jpg", size=SIZE)
    write_mask(root / "a.png", [1])
    monkeypatch.setattr(mask_format, "mask_counts", locked)
    (entry,) = scan_mask_folder(root).images
    assert entry.refused == [SHAPE_INVALID] and entry.shapes == []


def test_a_folder_of_smoothed_0_255_masks_is_read_as_one_region_of_255(tmp_path, make_image):
    root = tmp_path / "set"
    pixels = np.zeros((SIZE[1], SIZE[0]), dtype=np.uint8)
    pixels[5:20, 5:25] = 255
    pixels[4, 5:25] = np.arange(100, 200, 5)  # a smoothed edge: 20 grey values
    root.mkdir()
    Image.fromarray(pixels).save(root / "a_mask.png")
    make_image(root / "a.jpg", size=SIZE)
    counts = mask_counts(root / "a_mask.png")
    assert is_smoothed([counts], []) and not is_smoothed([counts], ["background", "Cell", "Dust"])
    assert not is_smoothed([{0: 5, 1: 3, 2: 2}], []) and not is_smoothed([], [])
    (entry,) = scan_mask_folder(root).images
    (shape,) = entry.shapes
    assert shape.name == "255" and shape.data[1] == (*range(130, 200, 5), 255)
    assert value_shapes(root / "a_mask.png", [0, 3], [], smoothed=True) == []


def write_ids(path, ids):
    """A mask with an object (a block of pixels) for each id."""
    pixels = np.zeros((SIZE[1], SIZE[0]), dtype=np.uint16)
    for number, value in enumerate(ids):
        pixels[1 + 3 * number : 3 + 3 * number, 2:20] = value
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixels).save(path)
    return path


def test_the_instance_table_gives_each_id_its_class(tmp_path):
    table = {"masks/a.png": [{"id": 1, "class": "Cell"}, {"id": 2, "class": "Cell"}, {"id": 5, "class": " "}]}
    (tmp_path / "instances.json").write_text(json.dumps(table), encoding="utf-8")
    assert read_instances(tmp_path) == {"masks/a.png": {1: "Cell", 2: "Cell"}}
    path = write_ids(tmp_path / "a.png", [1, 2, 3])
    shapes = instance_shapes(path, mask_counts(path), {1: "Cell", 2: "Cell"})
    assert [(shape.name, shape.kind, shape.data[1], shape.order) for shape in shapes] == [
        ("Cell", "instance", (1,), (1.0,)),
        ("Cell", "instance", (2,), (2.0,)),
    ]  # id 3 has no class, 0 is the background


def test_a_damaged_instance_table_is_ignored(tmp_path):
    assert read_instances(tmp_path) == {}
    for text in ("{", "[]", '{"a": 3}'):
        (tmp_path / "instances.json").write_text(text, encoding="utf-8")
        assert read_instances(tmp_path) == {} or read_instances(tmp_path) == {"a": {}}
    (tmp_path / "instances.json").write_text('{"a.png": [{"id": true, "class": "x"}, 4]}', encoding="utf-8")
    assert read_instances(tmp_path) == {"a.png": {}}
    (tmp_path / "instances.json").write_bytes(bytes([0xFF, 0xFE]))
    assert read_instances(tmp_path) == {}


def test_a_folder_with_instance_ids_reads_every_object_without_the_few_values_check(tmp_path, make_image):
    root = tmp_path / "set"
    make_image(root / "images" / "a.jpg", seed=1, size=SIZE)
    ids = list(range(1, 11))  # ten objects: more values than a mask of classes has
    write_ids(root / "masks" / "a.png", ids)
    table = {"masks/a.png": [{"id": number, "class": "Cell" if number % 2 else "Dust"} for number in ids]}
    (root / "instances.json").write_text(json.dumps(table), encoding="utf-8")
    scan = scan_mask_folder(root)
    (entry,) = scan.images
    assert [shape.name for shape in entry.shapes] == ["Cell", "Dust"] * 5
    assert scan.unlisted == 0 and scan.orphans == 0


def test_binary_masks_of_a_class_folder_or_an_ending_are_the_regions_of_that_class(tmp_path, make_image):
    root = tmp_path / "set"
    for number, name in enumerate(("a", "ab", "c")):
        make_image(root / "images" / f"{name}.jpg", seed=number, size=SIZE)
    write_mask(root / "masks" / "Cell" / "a.png", [255])
    write_mask(root / "masks" / "Dust" / "a.png", [1])
    write_mask(root / "masks" / "Cell" / "ab.png", [255])
    write_mask(root / "masks" / "ab_Dust.png", [255])
    write_mask(root / "masks" / "c_mask.png", [255])  # the mask of the image itself, not of a class "mask"
    write_mask(root / "masks" / "Cell" / "gone.png", [255])  # no image of that name
    scan = scan_mask_folder(root)
    by_name = {entry.candidate.name: entry for entry in scan.images}
    assert sorted(by_name) == ["a.jpg", "ab.jpg"]  # c has only a "_mask" file in masks/: not a class
    assert [shape.name for shape in by_name["a.jpg"].shapes] == ["Cell", "Dust"]
    assert sorted(shape.name for shape in by_name["ab.jpg"].shapes) == [
        "Cell",
        "Dust",
    ]  # not mixed up with "a"
    dust = next(shape for shape in by_name["a.jpg"].shapes if shape.name == "Dust")
    assert dust.data[1] == (1,)  # the union of the values other than 0
    assert scan.orphans == 0


def test_an_empty_or_unreadable_class_mask_gives_no_region(tmp_path, make_image, monkeypatch):
    root = tmp_path / "set"
    make_image(root / "images" / "a.jpg", seed=1, size=SIZE)
    make_image(root / "images" / "b.jpg", seed=2, size=SIZE)
    write_mask(root / "masks" / "Cell" / "a.png", [])
    write_mask(root / "masks" / "Cell" / "b.png", [255])
    monkeypatch.setattr(mask_format, "mask_counts", lambda path: locked(path) if path.stem == "b" else {0: 1})
    by_name = {entry.candidate.name: entry for entry in scan_mask_folder(root).images}
    assert by_name["a.jpg"].shapes == [] and by_name["a.jpg"].refused == []
    assert by_name["b.jpg"].shapes == [] and by_name["b.jpg"].refused == [SHAPE_INVALID]
