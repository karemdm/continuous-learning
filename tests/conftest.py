from pathlib import Path

import pytest
from PIL import Image

FORMAT_BY_EXTENSION = {
    ".jpg": "JPEG",
    ".jpeg": "JPEG",
    ".png": "PNG",
    ".bmp": "BMP",
    ".tif": "TIFF",
    ".tiff": "TIFF",
    ".webp": "WEBP",
}


def write_image(path: Path, seed: int = 0, size=(64, 48), orientation: int | None = None, mode="RGB") -> Path:
    """Write a small picture whose bytes depend on ``seed`` (so two seeds are two different images)."""
    image = Image.new("RGB", size, ((seed * 37) % 256, (seed * 91) % 256, (seed * 53) % 256))
    for step in range(3):  # a few distinct pixels, so that no two seeds give the same file
        image.putpixel(((seed + step * 7) % size[0], (seed // 3 + step) % size[1]), (255, 255, 255))
    if mode != "RGB":
        image = image.convert(mode)
    options = {}
    if orientation is not None:
        exif = Image.Exif()
        exif[0x0112] = orientation
        options["exif"] = exif
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, FORMAT_BY_EXTENSION[path.suffix.lower()], **options)
    return path


@pytest.fixture
def make_image():
    return write_image
