import errno
import io

import numpy as np
import pytest
from PIL import Image

from continuous_learning.core import storage
from continuous_learning.core.errors_data import ImageRefused
from continuous_learning.core.errors_projects import DiskFull, WriteFailed
from continuous_learning.data.media import display, thumbnails
from continuous_learning.data.media.thumbnails import THUMB_SIZE, content_type_of, read_image, thumb_name


def refusal(path, thumb=None):
    with pytest.raises(ImageRefused) as caught:
        read_image(path, thumb)
    return caught.value


@pytest.mark.parametrize(
    ("name", "extension", "kind"),
    [
        ("a.jpg", ".jpg", "image/jpeg"),
        ("a.png", ".png", "image/png"),
        ("a.bmp", ".bmp", "image/bmp"),
        ("a.tif", ".tiff", "image/tiff"),
        ("a.webp", ".webp", "image/webp"),
    ],
)
def test_format_is_read_from_the_bytes(tmp_path, make_image, name, extension, kind):
    path = make_image(tmp_path / name, size=(80, 60))
    info = read_image(path)
    assert (info.width, info.height, info.extension, info.content_type) == (80, 60, extension, kind)


def test_real_format_wins_over_the_extension(tmp_path, make_image):
    png = make_image(tmp_path / "a.png")
    disguised = png.rename(tmp_path / "photo.jpg")
    assert read_image(disguised).extension == ".png"


@pytest.mark.parametrize("orientation", [5, 6, 7, 8])
def test_exif_rotation_swaps_the_dimensions(tmp_path, make_image, orientation):
    path = make_image(tmp_path / "a.jpg", size=(100, 40), orientation=orientation)
    info = read_image(path, tmp_path / "t.webp")
    assert (info.width, info.height) == (40, 100)
    with Image.open(tmp_path / "t.webp") as thumb:
        assert thumb.size == (40, 100)


@pytest.mark.parametrize("orientation", [1, 2, 3, 4])
def test_exif_without_a_quarter_turn_keeps_the_dimensions(tmp_path, make_image, orientation):
    path = make_image(tmp_path / "a.jpg", size=(100, 40), orientation=orientation)
    info = read_image(path)
    assert (info.width, info.height) == (100, 40)


def test_orientation_moves_the_pixels(tmp_path):
    image = Image.new("RGB", (60, 20), (255, 255, 255))
    for x in range(10):
        for y in range(20):
            image.putpixel((x, y), (255, 0, 0))  # red band on the left
    exif = Image.Exif()
    exif[0x0112] = 6  # to be upright the picture turns 90 degrees clockwise: the left band ends on top
    image.save(tmp_path / "a.png", exif=exif)
    read_image(tmp_path / "a.png", tmp_path / "t.webp")
    with Image.open(tmp_path / "t.webp") as thumb:
        rgb = thumb.convert("RGB")
        top, bottom = rgb.getpixel((10, 2)), rgb.getpixel((10, 55))
    assert top[0] > 200 and top[1] < 80
    assert bottom[1] > 200


def test_invalid_orientation_value_is_taken_as_upright(tmp_path):
    image = Image.new("RGB", (50, 30))
    exif = Image.Exif()
    exif[0x0112] = 42
    image.save(tmp_path / "a.png", exif=exif)
    info = read_image(tmp_path / "a.png")
    assert (info.width, info.height) == (50, 30)


def test_thumbnail_is_small_webp(tmp_path, make_image):
    path = make_image(tmp_path / "big.png", size=(1000, 500))
    target = tmp_path / "cache" / "a" / "t.webp"
    read_image(path, target)
    with Image.open(target) as thumb:
        assert thumb.format == "WEBP"
        assert thumb.size == (THUMB_SIZE, THUMB_SIZE // 2)
    assert list(target.parent.glob("*.tmp")) == []


def test_small_image_is_not_enlarged(tmp_path, make_image):
    read_image(make_image(tmp_path / "s.png", size=(40, 30)), tmp_path / "t.webp")
    with Image.open(tmp_path / "t.webp") as thumb:
        assert thumb.size == (40, 30)


def test_transparent_pixels_show_the_background(tmp_path):
    Image.new("RGBA", (30, 30), (255, 0, 0, 0)).save(tmp_path / "a.png")
    read_image(tmp_path / "a.png", tmp_path / "t.webp")
    with Image.open(tmp_path / "t.webp") as thumb:
        assert thumb.mode == "RGB"
        assert all(abs(a - b) <= 2 for a, b in zip(thumb.getpixel((5, 5)), display.BACKGROUND, strict=True))


@pytest.mark.parametrize("mode", ["L", "P", "CMYK", "1", "LA", "I;16", "I", "F"])
def test_other_modes_make_a_thumbnail(tmp_path, mode):
    base = Image.linear_gradient("L").resize((40, 30))
    wide = Image.fromarray(np.asarray(base, dtype=np.uint16) * 200)  # 16-bit, mode I;16
    image = wide if mode == "I;16" else base.convert(mode)
    path = tmp_path / "a.tif"
    image.save(path)
    read_image(path, tmp_path / "t.webp")
    with Image.open(tmp_path / "t.webp") as thumb:
        assert thumb.size == (40, 30)


def test_16_bit_range_is_scaled_to_8_bits(tmp_path):
    Image.new("I;16", (20, 20), 65535).save(tmp_path / "a.tif")
    read_image(tmp_path / "a.tif", tmp_path / "t.webp")
    with Image.open(tmp_path / "t.webp") as thumb:
        assert thumb.convert("L").getpixel((3, 3)) > 240


def test_flat_float_image_does_not_divide_by_zero(tmp_path):
    Image.new("F", (10, 10), 3.0).save(tmp_path / "a.tif")
    read_image(tmp_path / "a.tif", tmp_path / "t.webp")
    assert (tmp_path / "t.webp").is_file()


def test_large_jpeg_uses_the_reduced_decoder(tmp_path, make_image):
    path = make_image(tmp_path / "big.jpg", size=(3000, 2000))
    info = read_image(path, tmp_path / "t.webp")
    assert (info.width, info.height) == (3000, 2000)  # the size reported is the real one, not the drafted one
    with Image.open(tmp_path / "t.webp") as thumb:
        assert max(thumb.size) == THUMB_SIZE


def test_large_png_is_reduced_before_the_resize(tmp_path):
    Image.new("RGB", (2400, 1200), (10, 200, 30)).save(tmp_path / "big.png")
    read_image(tmp_path / "big.png", tmp_path / "t.webp")
    with Image.open(tmp_path / "t.webp") as thumb:
        assert thumb.size == (THUMB_SIZE, THUMB_SIZE // 2)


def test_zero_size_is_not_an_image(tmp_path):
    (tmp_path / "a.png").write_bytes(b"")
    assert refusal(tmp_path / "a.png").code == "not_an_image"


def test_text_with_an_image_extension_is_not_an_image(tmp_path):
    (tmp_path / "a.jpg").write_text("hello, I am not a picture", encoding="utf-8")
    assert refusal(tmp_path / "a.jpg").code == "not_an_image"


def test_another_image_format_is_not_accepted(tmp_path):
    Image.new("RGB", (10, 10)).save(tmp_path / "a.gif")
    assert refusal(tmp_path / "a.gif").code == "not_an_image"


def test_truncated_jpeg_is_refused_when_decoded(tmp_path, make_image):
    path = make_image(tmp_path / "a.jpg", size=(400, 300))
    path.write_bytes(path.read_bytes()[:-400])
    assert read_image(path).width == 400  # the header alone is fine
    assert refusal(path, tmp_path / "t.webp").code == "truncated_image"
    assert not (tmp_path / "t.webp").exists()


def test_truncated_png_is_refused(tmp_path, make_image):
    path = make_image(tmp_path / "a.png", size=(300, 300))
    path.write_bytes(path.read_bytes()[:-120])
    assert refusal(path, tmp_path / "t.webp").code == "truncated_image"


def test_garbled_data_is_corrupted(tmp_path):
    path = tmp_path / "a.png"
    Image.effect_noise((200, 200), 80).convert("RGB").save(path)  # noise: a long compressed stream
    data = bytearray(path.read_bytes())
    start = data.index(b"IDAT") + 4
    data[start : start + 24] = bytes([255]) * 24  # the compressed stream no longer starts like one
    path.write_bytes(bytes(data))
    assert refusal(path, tmp_path / "t.webp").code == "corrupted_image"


def test_missing_file_is_unreadable(tmp_path):
    assert refusal(tmp_path / "nothing.png").code == "unreadable_file"


@pytest.fixture
def small_limit(monkeypatch):
    monkeypatch.setattr(thumbnails, "MAX_PIXELS", 1000)
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 1000)


def test_picture_over_the_pixel_limit_is_refused(tmp_path, make_image, small_limit):
    path = make_image(tmp_path / "a.png", size=(40, 30))  # 1,200 pixels: over the limit, under twice
    error = refusal(path)
    assert error.code == "image_too_large"
    assert error.params == {"pixels": 0, "max": 0}  # in megapixels, rounded: far below one here


def test_decompression_bomb_is_refused_not_crashed(tmp_path, make_image, small_limit):
    path = make_image(tmp_path / "a.png", size=(100, 100))  # ten times the limit: Pillow refuses it itself
    assert refusal(path, tmp_path / "t.webp").code == "image_too_large"


def test_limit_is_set_explicitly():
    assert Image.MAX_IMAGE_PIXELS == thumbnails.MAX_PIXELS == 256_000_000


def test_names_and_types():
    assert thumb_name("abc") == "abc.webp"
    assert content_type_of(".png") == "image/png"
    assert content_type_of(".xyz") == "application/octet-stream"


def fail_with(error):
    def replace(source, target):
        raise error

    return replace


def test_full_disk_while_writing_the_thumbnail(tmp_path, make_image, monkeypatch):
    path = make_image(tmp_path / "a.png")
    monkeypatch.setattr(storage, "replace_file", fail_with(OSError(errno.ENOSPC, "full")))
    with pytest.raises(DiskFull):
        read_image(path, tmp_path / "cache" / "t.webp")
    assert list((tmp_path / "cache").glob("*")) == []  # no temporary file is left


def test_other_write_failure_is_not_taken_for_a_bad_image(tmp_path, make_image, monkeypatch):
    path = make_image(tmp_path / "a.png")
    monkeypatch.setattr(storage, "replace_file", fail_with(OSError(errno.EIO, "io")))
    with pytest.raises(WriteFailed):
        read_image(path, tmp_path / "cache" / "t.webp")
    assert list((tmp_path / "cache").glob("*")) == []


def test_decoder_value_error_is_corrupted(tmp_path, make_image, monkeypatch):
    path = make_image(tmp_path / "a.png")

    def broken(image, target, size, quality, screen=None):
        raise ValueError("bad")

    monkeypatch.setattr(thumbnails, "_write_thumbnail", broken)
    assert refusal(path, tmp_path / "t.webp").code == "corrupted_image"


def test_an_image_can_be_read_from_its_bytes_in_memory(tmp_path, make_image):
    path = make_image(tmp_path / "a.png", size=(80, 60))
    info = read_image(io.BytesIO(path.read_bytes()), tmp_path / "t.webp")
    assert (info.width, info.height, info.extension) == (80, 60, ".png")
    assert (tmp_path / "t.webp").is_file()
    assert refusal(io.BytesIO(b"not an image")).code == "not_an_image"


def test_a_screen_sized_view_is_upright_and_bounded_by_the_size_asked(tmp_path, make_image):
    path = make_image(tmp_path / "wide.png", size=(900, 300))
    target = tmp_path / "screen.jpg"
    thumbnails.read_image(path, target, 600, 80)
    with Image.open(target) as view:
        assert view.size == (600, 200)
    assert thumbnails.screen_name("abc") == "abc.screen.jpg"


def test_the_screen_view_comes_from_the_same_decoding_only_for_a_picture_bigger_than_it(tmp_path, make_image):
    large = make_image(tmp_path / "large.jpg", size=(5120, 2560))
    small = make_image(tmp_path / "small.jpg", size=(2560, 1280))
    thumbnails.read_image(large, tmp_path / "large.webp", screen=tmp_path / "large.screen.jpg")
    thumbnails.read_image(small, tmp_path / "small.webp", screen=tmp_path / "small.screen.jpg")
    with Image.open(tmp_path / "large.screen.jpg") as view, Image.open(tmp_path / "large.webp") as thumb:
        assert (view.format, view.size, thumb.size) == ("JPEG", (2560, 1280), (THUMB_SIZE, THUMB_SIZE // 2))
    assert (tmp_path / "small.webp").is_file() and not (tmp_path / "small.screen.jpg").exists()
