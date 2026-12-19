"""Tests of ``data/formats/shape_scan.py``."""

import numpy as np
import pytest
from PIL import Image

from continuous_learning.data.formats.box_scan import ImageIndex
from continuous_learning.data.formats.shape_scan import (
    COCO_RLE,
    CVAT_MASK,
    RINGS,
    VALUES,
    Located,
    RawShape,
    decode_coco_string,
    mask_values,
    relative_ring,
    scanned_shape_mask,
)
from continuous_learning.labeling.shapes.mask_pixels import rle_encode

WIDTH, HEIGHT = 20, 10


def encode_coco_string(counts):
    """The compressed COCO run-length, as the COCO API writes it (the inverse of the reader)."""
    text = []
    for position, value in enumerate(counts):
        if position > 2:
            value -= counts[position - 2]
        more = True
        while more:
            code = value & 0x1F
            value >>= 5
            more = not ((value == 0 and not code & 0x10) or (value == -1 and code & 0x10))
            if more:
                code |= 0x20
            text.append(chr(code + 48))
    return "".join(text)


def block():
    mask = np.zeros((HEIGHT, WIDTH), dtype=bool)
    mask[2:6, 3:9] = True
    return mask


def test_a_ring_is_read_from_pairs_of_numbers():
    assert relative_ring([0, 0, 10, 0, 10, 5], (20, 10)) == ((0.0, 0.0), (0.5, 0.0), (0.5, 0.5))
    assert relative_ring([0, 0, 10, 0], (20, 10)) is None  # two points
    assert relative_ring([0, 0, 10, 0, 10], (20, 10)) is None  # odd
    assert relative_ring([0, 0, 10, 0, 10, float("nan")], (20, 10)) is None
    assert relative_ring([0, 0, 10, 0, 10, True], (20, 10)) is None


def test_the_compressed_coco_string_round_trips():
    mask = block()
    counts = rle_encode(mask)["counts"]
    assert decode_coco_string(encode_coco_string(counts)) == counts
    with pytest.raises(ValueError):
        decode_coco_string("\x01")
    with pytest.raises(ValueError):
        decode_coco_string("o")  # a group that says another one follows, and nothing follows


def test_every_kind_becomes_the_pixels_of_the_image(tmp_path):
    mask = block()
    rle = rle_encode(mask)
    compressed = {"size": rle["size"], "counts": encode_coco_string(rle["counts"])}
    ring = (
        (3 / WIDTH, 2 / HEIGHT),
        (9 / WIDTH, 2 / HEIGHT),
        (9 / WIDTH, 6 / HEIGHT),
        (3 / WIDTH, 6 / HEIGHT),
    )
    inside = mask[2:6, 3:9]
    runs = rle_encode(inside.T)["counts"]  # row by row inside the box = column-major of the transpose
    file = tmp_path / "m.png"
    Image.fromarray(mask.astype(np.uint8) * 7).save(file)
    shapes = [
        RawShape("a", RINGS, (ring,)),
        RawShape("a", COCO_RLE, rle),
        RawShape("a", COCO_RLE, compressed),
        RawShape("a", CVAT_MASK, (tuple(runs), 3, 2, 6, 4)),
        RawShape("a", VALUES, (file, (7,))),
    ]
    files = {}
    for shape in shapes:
        assert (scanned_shape_mask(shape, WIDTH, HEIGHT, files) == mask).all()
    assert file in files  # read once, kept for the next shape of the image


def test_a_cvat_mask_is_cut_to_the_image_and_must_fill_its_box():
    cut = scanned_shape_mask(RawShape("a", CVAT_MASK, ((0, 16), 18, 8, 4, 4)), WIDTH, HEIGHT, {})
    assert cut.sum() == 4 and cut[8:10, 18:20].all()
    with pytest.raises(ValueError):
        scanned_shape_mask(RawShape("a", CVAT_MASK, ((0, 3), 0, 0, 2, 2)), WIDTH, HEIGHT, {})


def test_a_cvat_mask_box_much_larger_than_the_image_is_refused_before_it_is_drawn():
    side = 100_000
    with pytest.raises(ValueError):
        scanned_shape_mask(RawShape("a", CVAT_MASK, ((0, side * side), 0, 0, side, side)), WIDTH, HEIGHT, {})


def test_a_mask_file_with_an_alpha_channel_gives_its_grey_or_colour_values(tmp_path):
    grey = np.zeros((HEIGHT, WIDTH, 2), dtype=np.uint8)
    grey[2:4, 3:5, 0] = 7
    grey[..., 1] = 255
    Image.fromarray(grey, "LA").save(tmp_path / "la.png")
    assert mask_values(tmp_path / "la.png")[2, 3] == 7
    assert (
        scanned_shape_mask(RawShape("a", VALUES, (tmp_path / "la.png", (7,))), WIDTH, HEIGHT, {}).sum() == 4
    )
    colour = np.zeros((HEIGHT, WIDTH, 4), dtype=np.uint8)
    colour[0, 0] = (1, 2, 3, 255)
    Image.fromarray(colour, "RGBA").save(tmp_path / "rgba.png")
    assert mask_values(tmp_path / "rgba.png")[0, 0] == (1 << 16) | (2 << 8) | 3


def test_geometry_that_does_not_fit_the_image_is_refused(tmp_path):
    with pytest.raises(ValueError):
        scanned_shape_mask(RawShape("a", COCO_RLE, {"size": [5, 5], "counts": [25]}), WIDTH, HEIGHT, {})
    with pytest.raises(ValueError):
        scanned_shape_mask(RawShape("a", COCO_RLE, ["not", "a", "map"]), WIDTH, HEIGHT, {})
    file = tmp_path / "small.png"
    Image.fromarray(np.zeros((3, 3), dtype=np.uint8)).save(file)
    with pytest.raises(ValueError):
        scanned_shape_mask(RawShape("a", VALUES, (file, (1,))), WIDTH, HEIGHT, {})


def test_located_finds_each_file_once_and_keeps_what_it_did_not_find(tmp_path, make_image):
    make_image(tmp_path / "a.jpg", size=(WIDTH, HEIGHT))
    make_image(tmp_path / "x" / "dup.jpg", seed=2)
    make_image(tmp_path / "y" / "dup.jpg", seed=3)
    located = Located(ImageIndex([tmp_path]))
    first = located.find("a.jpg")
    assert first is not None and first.size == (WIDTH, HEIGHT)
    assert located.find("./a.jpg") is first
    assert located.find("gone.jpg") is None and located.find("dup.jpg") is None
    assert located.find("") is None
    assert located.missing == ["gone.jpg", ""] and located.ambiguous == ["dup.jpg"]
    assert located.ordered() == [first]
