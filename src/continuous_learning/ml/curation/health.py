"""Image health: what one decode of each image says about it (Pillow and NumPy, no model, no network).

For each image of a project the health job measures, from a copy reduced to at most ``SIDE`` pixels on its
long side (so no number depends on the resolution) and seen as the app shows it (``data/media/display.py``: a
16-bit, 32-bit or float picture scaled to 8 bits by the range of its pixels, a transparent one laid on the
grey background), so a 12-bit sensor picture is not read as a white frame:

- ``readable``: the file decodes (a truncated or broken file does not);
- ``intact``: the bytes still hash to the image id (the id is the start of their SHA-256), so a changed file
  is told from an unchanged one; ``missing`` files are told when the results are read, by their path;
- ``width``, ``height`` and ``aspect`` (long side over short side), as displayed;
- ``brightness`` (mean grey, 0 to 1), ``contrast`` (standard deviation of the grey, 0 to 1) and
  ``sharpness`` (variance of the Laplacian of the grey, on a 0 to 255 scale).

The results are kept in ``<project>/curation/health.json`` by image id, so a rerun measures only the new
images (an image is named by its content, so its numbers never go stale) and the ones measured by an older
rule (``MEASURE_VERSION``). The file is read once and kept in memory while it is unchanged, so the Curation
screen does not parse a hundred thousand measures at each call. Nothing is decided here: the
filters of ``find_issues`` take thresholds that the person moves, with a conservative default, and no image
is ever excluded by itself.
"""

import hashlib
import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from continuous_learning.core.errors_projects import DamagedFile
from continuous_learning.core.stamp_cache import StampCache, file_stamp
from continuous_learning.core.storage import JsonObject, read_json, write_json
from continuous_learning.data.media.display import flatten, to_eight_bits

FORMAT_VERSION = 1
HEALTH_FILE = Path("curation") / "health.json"
SIDE = 512
ID_LENGTH = 16
CHUNK = 1 << 20
MEASURE_VERSION = 2  # 2: a wide or transparent picture is measured as it is shown
MEASURES: StampCache[str, Mapping[str, JsonObject]] = StampCache()  # the files read, while unchanged

TINY = "tiny"
ODD_SHAPE = "odd_shape"
UNIFORM = "uniform"
DARK = "dark"
BRIGHT = "bright"
BLURRY = "blurry"
UNREADABLE = "unreadable"
MISSING = "missing"
CHANGED = "changed"
ISSUES = (UNREADABLE, MISSING, CHANGED, TINY, ODD_SHAPE, UNIFORM, DARK, BRIGHT, BLURRY)


@dataclass(frozen=True)
class Thresholds:
    """Where a measure becomes a finding (conservative defaults; the person moves them).

    Attributes:
        min_side: an image whose short side has fewer pixels is ``tiny``.
        max_aspect: an image whose long side over short side is above this is ``odd_shape``.
        min_contrast: a contrast below this is ``uniform`` (a blank or flat frame).
        dark: a brightness below this is ``dark``.
        bright: a brightness above this is ``bright``.
        min_sharpness: a sharpness below this is ``blurry``.
    """

    min_side: int = 64
    max_aspect: float = 4.0
    min_contrast: float = 0.02
    dark: float = 0.08
    bright: float = 0.92
    min_sharpness: float = 25.0


def laplacian_variance(grey: np.ndarray) -> float:
    """Measure the sharpness of a grey picture as the variance of its Laplacian.

    Args:
        grey: float32 (height, width) on a 0 to 255 scale.

    Returns:
        The variance, 0 for a picture smaller than 3 x 3.
    """
    if min(grey.shape) < 3:
        return 0.0
    centre = grey[1:-1, 1:-1]
    laplacian = grey[:-2, 1:-1] + grey[2:, 1:-1] + grey[1:-1, :-2] + grey[1:-1, 2:] - 4.0 * centre
    return float(laplacian.var())


def file_matches_id(path: Path, image_id: str) -> bool:
    """Tell whether a file still holds the bytes its image id names.

    Args:
        path: the stored original.
        image_id: the image id (the first 16 hex digits of the SHA-256 of the bytes).

    Returns:
        True when the hash agrees.
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(CHUNK):
            digest.update(block)
    return digest.hexdigest()[:ID_LENGTH] == image_id


def measure_image(path: Path, image_id: str) -> JsonObject:
    """Measure one image with one decode.

    Args:
        path: the stored original.
        image_id: the image id.

    Returns:
        ``readable``, ``intact``, and (for a readable image) ``width``, ``height``, ``aspect``,
        ``brightness``, ``contrast``, ``sharpness`` and ``version`` (``MEASURE_VERSION``).
    """
    try:
        intact = file_matches_id(path, image_id)
    except OSError:
        return {"readable": False, "intact": False}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            with Image.open(path) as image:
                image.draft("L", (SIDE, SIDE))
                shown = flatten(to_eight_bits(ImageOps.exif_transpose(image)))
                width, height = shown.size
                small = shown.convert("L")
                small.thumbnail((SIDE, SIDE))
                grey = np.asarray(small, dtype=np.float32)
    except (OSError, SyntaxError, ValueError, EOFError, UnidentifiedImageError, Image.DecompressionBombError):
        return {"readable": False, "intact": intact}
    long, short = max(width, height), max(1, min(width, height))
    return {
        "readable": True,
        "intact": intact,
        "width": width,
        "height": height,
        "aspect": round(long / short, 3),
        "brightness": round(float(grey.mean()) / 255.0, 4),
        "contrast": round(float(grey.std()) / 255.0, 4),
        "sharpness": round(laplacian_variance(grey), 2),
        "version": MEASURE_VERSION,
    }


def is_current(measure: JsonObject) -> bool:
    """Tell whether the measures of an image follow the rule of this version (no need to measure it again).

    Args:
        measure: its measures (``measure_image``).

    Returns:
        False for a readable image measured by an older rule; True otherwise (an unreadable file stays so).
    """
    return not measure.get("readable") or measure.get("version") == MEASURE_VERSION


def read_health(project_dir: Path) -> Mapping[str, JsonObject]:
    """Read the measures of a project, from memory while the file is unchanged.

    Args:
        project_dir: the project folder.

    Returns:
        The measures by image id; empty when the job never ran. The mapping is shared by every caller: copy
        it before changing it.

    Raises:
        DamagedFile: if the file cannot be read or has not the expected shape.
        UnsupportedFormatVersion: if it is newer than this version understands.
    """
    path = project_dir / HEALTH_FILE
    try:
        stamp = file_stamp(path.stat())
    except OSError:
        return {}
    kept = MEASURES.get(str(path), stamp)
    if kept is not None:
        return kept
    token = MEASURES.token()
    data = read_json(path, FORMAT_VERSION)
    found = data.get("images")
    if not isinstance(found, dict) or not all(isinstance(item, dict) for item in found.values()):
        raise DamagedFile(path)
    measures = {str(key): dict(value) for key, value in found.items()}
    MEASURES.put_read(str(path), stamp, token, measures)
    return measures


def write_health(project_dir: Path, measures: Mapping[str, JsonObject]) -> None:
    """Write the measures of a project.

    Args:
        project_dir: the project folder.
        measures: the measures by image id.
    """
    path = project_dir / HEALTH_FILE
    write_json(path, {"format_version": FORMAT_VERSION, "images": dict(measures)})
    MEASURES.drop(str(path))


def issues_of(measure: JsonObject, present: bool, limits: Thresholds) -> list[str]:
    """Name what is wrong with an image at the given thresholds.

    Args:
        measure: its measures (``measure_image``).
        present: whether its file is on disk now.
        limits: the thresholds.

    Returns:
        The issues, from ``ISSUES``; empty for a healthy image.
    """
    if not present:
        return [MISSING]
    if not measure.get("readable"):
        return [UNREADABLE]
    found = [] if measure.get("intact") else [CHANGED]
    short = min(float(measure["width"]), float(measure["height"]))
    checks = (
        (TINY, short < limits.min_side),
        (ODD_SHAPE, float(measure["aspect"]) > limits.max_aspect),
        (UNIFORM, float(measure["contrast"]) < limits.min_contrast),
        (DARK, float(measure["brightness"]) < limits.dark),
        (BRIGHT, float(measure["brightness"]) > limits.bright),
        (BLURRY, float(measure["sharpness"]) < limits.min_sharpness),
    )
    return found + [name for name, hit in checks if hit]
