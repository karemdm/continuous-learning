"""Tests of display."""

import io

import numpy as np
import pytest
from PIL import Image

from continuous_learning.data.media import display

TWELVE_BITS = 4095


def ramp(top=TWELVE_BITS, shape=(64, 64)):
    return np.linspace(0, top, shape[0] * shape[1]).reshape(shape).astype(np.uint16)


def test_twelve_bit_values_fill_the_eight_bit_range():
    result = display.eight_bits(ramp(), sixteen=True)
    assert result.dtype == np.uint8
    assert result.min() == 0 and result.max() == 255
    assert 100 < result.mean() < 155


def test_a_few_hot_pixels_do_not_set_the_contrast():
    values = ramp()
    values[0, :3] = 65535
    assert display.eight_bits(values, sixteen=True).mean() > 100


def test_flat_pictures_use_the_range_of_the_format():
    assert display.eight_bits(np.full((4, 4), 65535, dtype=np.uint16), sixteen=True)[0, 0] == 255
    assert display.eight_bits(np.full((4, 4), 3.0, dtype=np.float32), sixteen=False)[0, 0] == 3
    assert display.eight_bits(np.full((4, 4), 1000, dtype=np.int32), sixteen=False)[0, 0] == 3


def test_eight_bit_values_in_a_wide_picture_are_kept():
    values = np.array([[0, 100, 255]], dtype=np.int32)
    assert display.eight_bits(values, sixteen=False).tolist() == [[0, 100, 255]]


def test_not_a_number_counts_as_zero_and_empty_stays_empty():
    values = np.array([[np.nan, 1000.0, 2000.0, np.inf]], dtype=np.float32)
    assert display.eight_bits(values, sixteen=False).dtype == np.uint8
    assert display.eight_bits(np.zeros((0, 0)), sixteen=True).shape == (0, 0)


def test_a_big_picture_is_sampled():
    values = ramp(shape=(1200, 1000))
    result = display.eight_bits(values, sixteen=True)
    assert result.shape == (1200, 1000) and result.max() == 255


def test_to_eight_bits_keeps_other_modes():
    image = Image.new("RGB", (4, 4))
    assert display.to_eight_bits(image) is image
    assert display.to_eight_bits(Image.fromarray(ramp())).mode == "L"


@pytest.mark.parametrize(
    ("name", "image", "expected"),
    [
        ("a.png", Image.new("RGB", (4, 4)), False),
        ("b.png", Image.fromarray(ramp()), True),
        ("c.tif", Image.new("RGB", (4, 4)), True),
        ("d.png", Image.new("RGBA", (4, 4), (255, 0, 0, 0)), True),
    ],
)
def test_needs_conversion(tmp_path, name, image, expected):
    image.save(tmp_path / name)
    assert display.needs_conversion(tmp_path / name) is expected


@pytest.mark.parametrize("name", ["a.png", "a.tif"])
def test_displayable_png_of_a_sixteen_bit_picture_is_bright(tmp_path, name):
    Image.fromarray(ramp()).save(tmp_path / name)
    with Image.open(io.BytesIO(display.displayable_png(tmp_path / name))) as shown:
        assert shown.format == "PNG" and shown.mode == "L" and shown.size == (64, 64)
        assert np.asarray(shown).max() == 255


def test_displayable_png_of_a_cmyk_tiff_is_rgb(tmp_path):
    Image.new("CMYK", (4, 4)).save(tmp_path / "a.tif")
    with Image.open(io.BytesIO(display.displayable_png(tmp_path / "a.tif"))) as shown:
        assert shown.mode == "RGB"


def cut_out():
    image = Image.new("RGBA", (4, 4), (255, 0, 0, 0))
    image.putpixel((1, 1), (0, 0, 255, 255))
    image.putpixel((2, 2), (255, 255, 255, 128))
    return image


def test_flatten_lays_transparent_pixels_on_the_background():
    flat = display.flatten(cut_out())
    assert flat.mode == "RGB"
    assert flat.getpixel((0, 0)) == display.BACKGROUND
    assert flat.getpixel((1, 1)) == (0, 0, 255)
    assert flat.getpixel((2, 2)) == (192, 192, 192)
    grey = Image.new("L", (4, 4))
    assert display.flatten(grey) is grey


def test_flatten_reads_the_transparent_colour_of_a_palette_picture(tmp_path):
    palette = Image.new("P", (4, 4), 0)
    palette.putpalette([255, 0, 0, 0, 0, 255])
    palette.putpixel((1, 1), 1)
    palette.save(tmp_path / "p.png", transparency=0)
    with Image.open(tmp_path / "p.png") as opened:
        flat = display.flatten(opened)
    assert flat.getpixel((0, 0)) == display.BACKGROUND
    assert flat.getpixel((1, 1)) == (0, 0, 255)


def test_displayable_png_of_a_transparent_picture_shows_the_background(tmp_path):
    cut_out().save(tmp_path / "a.png")
    with Image.open(io.BytesIO(display.displayable_png(tmp_path / "a.png"))) as shown:
        assert shown.mode == "RGB" and shown.getpixel((0, 0)) == display.BACKGROUND
