"""Turning an exported picture upright, so its pixels match the annotations written beside it.

The app shows and annotates every picture after applying its EXIF orientation. A reader that ignores the tag
(most training code) would see the raw pixels instead, and the boxes would land elsewhere. So an exported
picture that carries a rotation or a mirror gets that turn applied to its pixels and the tag dropped, as
Roboflow (auto-orient) and CVAT do.
"""

import io
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError

ORIENTATION_TAG = 0x0112
UPRIGHT = 1
JPEG_QUALITY = 95


def upright_bytes(source: Path) -> bytes | None:
    """Return the picture turned upright, when its EXIF orientation says it is shown turned or mirrored.

    Args:
        source: the picture in the store.

    Returns:
        The bytes of the same format with the turn applied and no orientation tag, or None when the file
        can be copied as is (no tag, already upright, or not a picture this reader opens).
    """
    try:
        with Image.open(source) as opened:
            orientation = opened.getexif().get(ORIENTATION_TAG, UPRIGHT)
            if orientation == UPRIGHT or orientation not in range(2, 9):
                return None
            kind = opened.format
            icc = opened.info.get("icc_profile")
            turned = ImageOps.exif_transpose(opened)
            exif = turned.getexif()
            exif.pop(ORIENTATION_TAG, None)
            options: dict[str, object] = {"exif": exif.tobytes()}
            if icc:
                options["icc_profile"] = icc
            if kind == "JPEG":
                options["quality"] = JPEG_QUALITY
            buffer = io.BytesIO()
            turned.save(buffer, kind, **options)
    except (OSError, UnidentifiedImageError, ValueError):
        return None
    return buffer.getvalue()
