"""Turning an exported picture upright, so its pixels match the annotations written beside it.

The app shows and annotates every picture after applying its EXIF orientation. A reader that ignores the tag
(most training code) would see the raw pixels instead, and the boxes would land elsewhere. So an exported
picture that carries a rotation or a mirror gets that turn applied to its pixels and the tag dropped, as
Roboflow (auto-orient) and CVAT do.
"""

import io
from pathlib import Path

from PIL import Image, ImageOps

from continuous_learning.core.errors_projects import DamagedFile

ORIENTATION_TAG = 0x0112
UPRIGHT = 1
JPEG_QUALITY = 95


def upright_bytes(source: Path) -> bytes | None:
    """Return the picture turned upright, when its EXIF orientation says it is shown turned or mirrored.

    Pillow raises many types for a damaged file (``OSError``, ``SyntaxError``, ``struct.error``,
    ``DecompressionBombError``...), so any failure counts: a picture that cannot be opened or turned is
    damaged, while a damaged tag alone leaves the picture as the app shows it (untouched, as import does).

    Args:
        source: the picture in the store.

    Returns:
        The bytes of the same format with the turn applied and no orientation tag, or None when the file
        can be copied as is (no tag, already upright, or a tag that cannot be read).

    Raises:
        DamagedFile: if the picture cannot be opened, or cannot be turned.
    """
    try:
        opened = Image.open(source)
    except Exception as error:
        raise DamagedFile(source) from error
    with opened:
        try:
            orientation = opened.getexif().get(ORIENTATION_TAG, UPRIGHT)
        except Exception:
            return None
        if orientation == UPRIGHT or orientation not in range(2, 9):
            return None
        try:
            return _turned(opened)
        except Exception as error:
            raise DamagedFile(source) from error


def _turned(opened: Image.Image) -> bytes:
    """Encode a picture with its EXIF turn applied, in its own format and without the orientation tag.

    Args:
        opened: the picture, whose tag says it is shown turned or mirrored.

    Returns:
        The bytes of the picture turned upright, keeping its colour profile.
    """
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
    return buffer.getvalue()
