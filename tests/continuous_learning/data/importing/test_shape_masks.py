import numpy as np
from PIL import Image

from continuous_learning.data.importing import shape_masks
from continuous_learning.data.importing.shape_masks import (
    is_smoothed,
    mask_counts,
    scan_mask_folder,
    value_shapes,
)
from continuous_learning.data.importing.shape_scan import SHAPE_INVALID, VALUES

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
    monkeypatch.setattr(shape_masks, "mask_counts", locked)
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
