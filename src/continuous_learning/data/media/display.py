"""Showing images that a browser cannot show as they are: 16-bit, float and TIFF pictures.

A 16-bit picture rarely fills the range 0 to 65535: a sensor of 12 bits writes 0 to 4095, so scaling by the
full range gives a picture that is almost black. ``eight_bits`` chooses the range from the pixels instead:
the 0.5 and 99.5 percentiles (a few hot or dead pixels do not set the contrast), the minimum and maximum when
those are equal, and the full range of the format for a flat picture. Values that already fit in 0 to 255
in a 32-bit integer or float picture are kept as they are.

The same rule is used for the thumbnail, for the picture in Label and for the input of the models
(``ml/workers/_embedding.py`` has a copy, because the workers do not import the program).
"""

import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

SIXTEEN_BIT = frozenset({"I;16", "I;16L", "I;16B", "I;16N"})
WIDE = SIXTEEN_BIT | {"I", "F"}
EIGHT_BITS = 255.0
SIXTEEN_BITS = 65535.0
LOW_PERCENTILE = 0.5
HIGH_PERCENTILE = 99.5
SAMPLE = 1_000_000  # pixels: the percentiles of a bigger picture are taken on an even grid of about this many
BROWSER_FORMATS = frozenset({"JPEG", "PNG", "BMP", "WEBP"})


def eight_bits(values: np.ndarray, sixteen: bool) -> np.ndarray:
    """Scale the pixels of a 16-bit, 32-bit or float picture to 8 bits.

    Args:
        values: the pixels, one channel.
        sixteen: True for a 16-bit picture (always windowed); False for a 32-bit integer or float one.

    Returns:
        ``uint8`` pixels of the same shape.
    """
    data = np.nan_to_num(values.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    if data.size == 0:
        return data.astype(np.uint8)
    low, high = float(data.min()), float(data.max())
    if not sixteen and low >= 0 and high <= EIGHT_BITS:
        return data.astype(np.uint8)
    step = max(1, int((data.size / SAMPLE) ** 0.5))
    sample = data[::step, ::step] if data.ndim == 2 else data.reshape(-1)[:: step * step]
    window = np.percentile(sample, (LOW_PERCENTILE, HIGH_PERCENTILE))
    if window[1] > window[0]:
        low, high = float(window[0]), float(window[1])
    if high <= low:
        low, high = 0.0, SIXTEEN_BITS if sixteen or high > EIGHT_BITS else EIGHT_BITS
    scaled = (data - low) * (EIGHT_BITS / (high - low))
    return scaled.clip(0, EIGHT_BITS).astype(np.uint8)


def to_eight_bits(image: Image.Image) -> Image.Image:
    """Give a 16-bit, 32-bit or float picture as an 8-bit grey one; any other picture as it is.

    Args:
        image: the decoded picture.

    Returns:
        A picture in mode ``L`` for the wide modes, else ``image``.
    """
    if image.mode not in WIDE:
        return image
    return Image.fromarray(eight_bits(np.asarray(image), image.mode in SIXTEEN_BIT))


def needs_conversion(path: Path) -> bool:
    """Tell whether a browser cannot show a stored picture as it is.

    Args:
        path: the stored original.

    Returns:
        True for a TIFF, or a 16-bit, 32-bit or float picture.
    """
    with Image.open(path) as image:
        return image.format not in BROWSER_FORMATS or image.mode in WIDE


def displayable_png(path: Path) -> bytes:
    """Make a PNG a browser can show of a stored picture: upright, 8 bits, the full size.

    Args:
        path: the stored original.

    Returns:
        The PNG bytes.
    """
    with Image.open(path) as opened:
        image = ImageOps.exif_transpose(opened)
        image.load()
    image = to_eight_bits(image)
    if image.mode not in {"L", "LA", "RGB", "RGBA"}:
        image = image.convert("RGBA" if "transparency" in image.info or "A" in image.mode else "RGB")
    buffer = io.BytesIO()
    image.save(buffer, "PNG", compress_level=1)
    return buffer.getvalue()
