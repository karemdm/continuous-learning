import shutil
from pathlib import Path

import numpy as np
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


def write_mask(path: Path, size=(64, 48)) -> Path:
    """Write a segmentation mask (two values) and return the path."""
    data = np.resize(np.array((0, 255), dtype=np.uint8), size[0] * size[1]).reshape(size[1], size[0])
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(data).save(path)
    return path


class Dataset:
    """Builds class folders with distinct images (and, when asked, a mask next to each photo)."""

    def __init__(self) -> None:
        self.seed = 1000

    def build(
        self, root: Path, spec: dict[str, int], inner: tuple[str, ...] = (), masks: bool = False
    ) -> Path:
        """Write ``root/<name>/<inner...>/<n>.jpg`` for every name of ``spec`` (the number of photos)."""
        for name, count in spec.items():
            for number in range(count):
                self.seed += 1
                folder = root.joinpath(name, *inner)
                write_image(folder / f"{number}.jpg", seed=self.seed)
                if masks:
                    write_mask(folder / f"{number}.png")
        return root


@pytest.fixture
def dataset():
    return Dataset()


# A workspace written by the code released before annotation types (format 1), not by hand: a project.json
# with ``tasks``, classes c001 Crack and c002 Free, the labels of four images (c001; c002 in a batch; c002 in
# a batch with a suggestion of c001; c001 then cleared) and the saved label index.
RELEASED = Path(__file__).parent / "continuous_learning" / "fixtures" / "released_format_1"


@pytest.fixture
def released_workspace(tmp_path):
    """Copy the released workspace into a temporary folder and give its root."""
    target = tmp_path / "released"
    shutil.copytree(RELEASED, target)
    return target
