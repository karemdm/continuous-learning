"""Showing images that a browser cannot show as they are: 16-bit, float and TIFF pictures.

A 16-bit picture rarely fills the range 0 to 65535: a sensor of 12 bits writes 0 to 4095, so scaling by the
full range gives a picture that is almost black. ``eight_bits`` chooses the range from the pixels instead:
the 0.5 and 99.5 percentiles (a few hot or dead pixels do not set the contrast), the minimum and maximum when
those are equal, and the full range of the format for a flat picture. Values that already fit in 0 to 255
in a 32-bit integer or float picture are kept as they are.

The same rule is used for the thumbnail, for the picture in Label, for the health measures of Curation and
for the input of the models (``ml/workers/_embedding.py`` has a copy, because the workers do not import the
program).

A picture with transparency is laid on one fixed grey (``BACKGROUND``, ``flatten``) in the same places,
so the colour a file keeps under its transparent pixels is never what a person or a model sees.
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
ALPHA_MODES = frozenset({"RGBA", "LA", "La", "PA", "RGBa"})
BACKGROUND = (128, 128, 128)  # the grey under transparent pixels, the same for the screens and the models


def has_alpha(image: Image.Image) -> bool:
    """Tell whether a picture has transparent pixels it may show.

    Args:
        image: the opened picture.

    Returns:
        True for a mode with an alpha channel or a picture with a transparent colour.
    """
    return image.mode in ALPHA_MODES or "transparency" in image.info


def flatten(image: Image.Image) -> Image.Image:
    """Lay a picture with transparency on ``BACKGROUND``; give any other picture as it is.

    Args:
        image: the decoded 8-bit picture.

    Returns:
        An ``RGB`` picture for one with transparency, else ``image``.
    """
    if not has_alpha(image):
        return image
    layer = image.convert("RGBA")
    return Image.alpha_composite(Image.new("RGBA", layer.size, (*BACKGROUND, 255)), layer).convert("RGB")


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
        True for a TIFF, a 16-bit, 32-bit or float picture, or one with transparency.
    """
    with Image.open(path) as image:
        return image.format not in BROWSER_FORMATS or image.mode in WIDE or has_alpha(image)


def displayable_png(path: Path) -> bytes:
    """Make a PNG a browser can show of a stored picture: upright, 8 bits, on ``BACKGROUND``, the full size.

    Args:
        path: the stored original.

    Returns:
        The PNG bytes.
    """
    with Image.open(path) as opened:
        image = ImageOps.exif_transpose(opened)
        image.load()
    image = flatten(to_eight_bits(image))
    if image.mode not in {"L", "RGB"}:
        image = image.convert("RGB")
    buffer = io.BytesIO()
    image.save(buffer, "PNG", compress_level=1)
    return buffer.getvalue()
