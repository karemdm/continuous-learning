"""Tests of export.upright."""

import io

from PIL import Image

from continuous_learning.data.export.upright import ORIENTATION_TAG, upright_bytes


def turned_picture(path, orientation, kind="JPEG", size=(200, 100)):
    """Write a picture whose pixels are ``size`` with an EXIF orientation tag, and return the path."""
    image = Image.new("RGB", size, (10, 20, 30))
    image.paste((250, 0, 0), (0, 0, 20, 10))  # a red corner at the top left of the raw pixels
    exif = Image.Exif()
    exif[ORIENTATION_TAG] = orientation
    image.save(path, format=kind, exif=exif.tobytes())
    return path


def test_a_turned_jpeg_is_written_upright_without_the_tag(tmp_path):
    data = upright_bytes(turned_picture(tmp_path / "a.jpg", 6))
    assert data is not None
    with Image.open(io.BytesIO(data)) as written:
        assert written.format == "JPEG"
        assert written.size == (100, 200)
        assert written.getexif().get(ORIENTATION_TAG, 1) == 1
        assert written.getpixel((95, 2))[0] > 200  # orientation 6 turns the top left corner to the top right


def test_every_turn_and_mirror_gives_the_size_shown(tmp_path):
    for orientation in range(2, 9):
        data = upright_bytes(turned_picture(tmp_path / f"{orientation}.png", orientation, "PNG"))
        assert data is not None
        with Image.open(io.BytesIO(data)) as written:
            assert written.size == ((100, 200) if orientation >= 5 else (200, 100))
            assert written.getexif().get(ORIENTATION_TAG, 1) == 1


def test_a_picture_already_upright_or_unreadable_is_copied_as_is(tmp_path):
    assert upright_bytes(turned_picture(tmp_path / "up.jpg", 1)) is None
    plain = tmp_path / "plain.jpg"
    Image.new("RGB", (8, 8)).save(plain)
    assert upright_bytes(plain) is None
    broken = tmp_path / "broken.jpg"
    broken.write_bytes(b"not a picture")
    assert upright_bytes(broken) is None
