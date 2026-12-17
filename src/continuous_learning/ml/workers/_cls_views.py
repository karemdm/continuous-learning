"""The images of the fine-tuning worker: 8-bit pixels decoded once and the random training views of them.

A view adds, by ``augmentation``, a random crop, a horizontal mirror and a brightness/contrast jitter and, for
images without orientation, a rotation by 90 degrees and a vertical mirror.
"""

from typing import Any

import _embedding
import numpy as np
from PIL import Image

CROP_SCALE = {"none": 1.0, "light": 0.85, "strong": 0.6}
JITTER = {"none": 0.0, "light": 0.1, "strong": 0.2}
EIGHT_BITS = 255.0


def load_pixels(
    items: list[dict[str, Any]], size: int, session: Any
) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Decode and squash images once, keeping them as 8-bit pixels.

    Args:
        items: ``[{id, path, ...}]``.
        size: the side of the square.
        session: the protocol session (``bad_image`` warnings).

    Returns:
        The items that could be read and their pixels, uint8 ``(n, size, size, 3)``.
    """
    kept: list[dict[str, Any]] = []
    arrays: list[np.ndarray] = []
    for item in items:
        try:
            image = _embedding.decode(str(item["path"])).resize((size, size), Image.Resampling.BICUBIC)
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            session.warning("bad_image", f"cannot read {item['id']}: {error}", {"image": item["id"]})
            continue
        kept.append(item)
        arrays.append(np.asarray(image, dtype=np.uint8))
    pixels = np.stack(arrays) if arrays else np.zeros((0, size, size, 3), dtype=np.uint8)
    return kept, pixels


def augment(pixels: np.ndarray, rng: np.random.Generator, level: str, rotations: bool) -> np.ndarray:
    """Make one random training view of an image.

    Args:
        pixels: uint8 ``(size, size, 3)``.
        rng: the random generator.
        level: ``none``, ``light`` or ``strong``.
        rotations: also rotate by 90 degrees and mirror vertically (images without orientation).

    Returns:
        float32 ``(size, size, 3)`` on a 0 to 1 scale.
    """
    size = pixels.shape[0]
    view = pixels
    scale = CROP_SCALE[level]
    if scale < 1.0:
        side = int(round(size * float(np.sqrt(rng.uniform(scale, 1.0)))))
        top, left = (int(rng.integers(0, size - side + 1)) for _ in range(2))
        crop = Image.fromarray(view[top : top + side, left : left + side])
        view = np.asarray(crop.resize((size, size), Image.Resampling.BICUBIC))
    if level != "none" and rng.random() < 0.5:
        view = view[:, ::-1]
    if rotations:
        view = np.rot90(view, int(rng.integers(0, 4)))
        if rng.random() < 0.5:
            view = view[::-1]
    values = view.astype(np.float32) / np.float32(EIGHT_BITS)
    jitter = JITTER[level]
    if jitter:
        contrast = np.float32(rng.uniform(1.0 - jitter, 1.0 + jitter))
        brightness = np.float32(rng.uniform(-jitter, jitter))
        values = np.clip((values - values.mean()) * contrast + values.mean() + brightness, 0.0, 1.0)
    return np.ascontiguousarray(values)
