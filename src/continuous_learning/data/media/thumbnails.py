"""Reading an image safely and making its thumbnail.

``read_image`` is the one place that opens user files with Pillow. It refuses what cannot be an image with a
reason code (``ImageRefused``), measures the size as a person sees it (EXIF orientation applied) and, when
asked, decodes the whole picture and writes a 256 px WebP thumbnail atomically. Decoding the picture is also
what finds a truncated file, so a file is only accepted after its thumbnail was made.

Very large pictures are accepted up to ``MAX_PIXELS`` (above that the file is refused as ``image_too_large``).
A JPEG is decoded at a reduced scale (``draft``) and any other format is shrunk by an integer factor
(``reduce``) before the final resize, so a 100 MP picture needs far less memory than its full size.
"""

import errno
import os
import re
import tempfile
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import numpy as np
from PIL import Image, UnidentifiedImageError

from continuous_learning.core.errors_data import ImageRefused
from continuous_learning.core.errors_projects import DiskFull, WriteFailed
from continuous_learning.core.storage import replace_file

THUMB_SIZE = 256  # pixels, long side
THUMB_QUALITY = 80
THUMB_METHOD = (
    2  # WebP encoder effort (0 fastest to 6 slowest): about 4x faster than 4 for 4% bigger files at this size
)
THUMB_EXTENSION = ".webp"
# Pillow format name -> (file extension kept in the store, content type)
FORMATS: dict[str, tuple[str, str]] = {
    "JPEG": (".jpg", "image/jpeg"),
    "PNG": (".png", "image/png"),
    "BMP": (".bmp", "image/bmp"),
    "TIFF": (".tiff", "image/tiff"),
    "WEBP": (".webp", "image/webp"),
}
# The decompression-bomb guard, set explicitly: 256 megapixels (16000 x 16000). Pillow's own default (about
# 89 MP) would refuse legitimate scans and survey photos; a picture over the limit is refused with a reason.
MAX_PIXELS = 256_000_000
Image.MAX_IMAGE_PIXELS = MAX_PIXELS

# EXIF orientation (tag 0x0112) -> the transposition that shows the picture upright
ORIENTATION_TAG = 0x0112
UPRIGHT: dict[int, Image.Transpose] = {
    2: Image.Transpose.FLIP_LEFT_RIGHT,
    3: Image.Transpose.ROTATE_180,
    4: Image.Transpose.FLIP_TOP_BOTTOM,
    5: Image.Transpose.TRANSPOSE,
    6: Image.Transpose.ROTATE_270,
    7: Image.Transpose.TRANSVERSE,
    8: Image.Transpose.ROTATE_90,
}
SWAPPING = frozenset({5, 6, 7, 8})  # orientations that exchange width and height
SIXTEEN_BIT = frozenset({"I;16", "I;16L", "I;16B", "I;16N"})


@dataclass(frozen=True)
class ImageInfo:
    """What is known about an accepted image.

    Attributes:
        width: width in pixels as displayed (EXIF orientation applied).
        height: height in pixels as displayed.
        extension: the extension of the real format (``.jpg``, ``.png``, ...), whatever the file was called.
        content_type: the media type of the real format.
    """

    width: int
    height: int
    extension: str
    content_type: str


def thumb_name(image_id: str) -> str:
    """Give the file name of the thumbnail of an image.

    Args:
        image_id: the image id.

    Returns:
        ``<id>.webp``.
    """
    return f"{image_id}{THUMB_EXTENSION}"


def content_type_of(extension: str) -> str:
    """Give the media type of a stored original from its extension.

    Args:
        extension: ``.jpg``, ``.png``, ``.bmp``, ``.tiff`` or ``.webp``.

    Returns:
        The media type; ``application/octet-stream`` for any other extension.
    """
    for known, kind in FORMATS.values():
        if known == extension:
            return kind
    return "application/octet-stream"


def read_image(path: Path | BinaryIO, thumb: Path | None = None) -> ImageInfo:
    """Check that a file is an image the program supports, measure it and optionally make its thumbnail.

    Without ``thumb`` only the header is read (fast, used for a file already validated before). With
    ``thumb`` the whole picture is decoded, which also finds a truncated or corrupted file.

    Args:
        path: the image file, or its bytes in an open binary stream.
        thumb: where to write the WebP thumbnail (atomically; the folder is created; no fsync, because the
            cache is disposable); None to skip it.

    Returns:
        The size as displayed and the real format.

    Raises:
        ImageRefused: ``not_an_image``, ``corrupted_image``, ``truncated_image``, ``image_too_large`` or
            ``unreadable_file``.
        DiskFull: if the thumbnail cannot be written for lack of space.
        WriteFailed: if the thumbnail cannot be written for another reason.
    """
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            with Image.open(path) as image:
                info = _inspect(image)
                if thumb is not None:
                    _write_thumbnail(image, thumb)
                return info
    except ImageRefused:
        raise
    except Image.DecompressionBombError as error:
        raise _too_large(error) from error
    except UnidentifiedImageError as error:
        raise ImageRefused("not_an_image") from error
    except OSError as error:
        raise _from_decoder(error) from error
    except (SyntaxError, ValueError, EOFError) as error:
        raise ImageRefused("corrupted_image") from error


def _from_decoder(error: OSError) -> ImageRefused:
    """Translate an ``OSError`` raised while opening or decoding.

    Args:
        error: the failure.

    Returns:
        The refusal: truncated, corrupted (a decoder error) or unreadable (a failure of the disk).
    """
    text = str(error).lower()
    if "truncated" in text:
        return ImageRefused("truncated_image")
    if isinstance(error, (PermissionError, FileNotFoundError, IsADirectoryError)):
        return ImageRefused("unreadable_file")
    return ImageRefused("corrupted_image")


def _too_large(error: BaseException | None = None, pixels: int = 0) -> ImageRefused:
    """Build the refusal of a picture over the pixel limit.

    Args:
        error: the Pillow error, which carries the pixel count in its text; may be None.
        pixels: the pixel count when it is known.

    Returns:
        The refusal, with the size and the limit in megapixels.
    """
    if not pixels and error is not None:
        numbers = re.findall(r"\d+", str(error))
        pixels = int(numbers[0]) if numbers else 0
    return ImageRefused("image_too_large", {"pixels": round(pixels / 1e6), "max": round(MAX_PIXELS / 1e6)})


def _inspect(image: Image.Image) -> ImageInfo:
    """Check the format and size of an opened image.

    Args:
        image: the image, opened but not decoded.

    Returns:
        Its size as displayed and its format.

    Raises:
        ImageRefused: ``not_an_image`` for a format outside ``FORMATS``; ``image_too_large`` over the limit.
    """
    known = FORMATS.get(image.format or "")
    if known is None:
        raise ImageRefused("not_an_image")
    width, height = image.size
    if width * height > MAX_PIXELS:
        raise _too_large(pixels=width * height)
    if width < 1 or height < 1:
        raise ImageRefused("corrupted_image")
    if _orientation(image) in SWAPPING:
        width, height = height, width
    return ImageInfo(width, height, known[0], known[1])


def _orientation(image: Image.Image) -> int:
    """Read the EXIF orientation.

    Args:
        image: the opened image.

    Returns:
        A value from 1 to 8; 1 (upright) when there is none or it is not valid.

    Raises:
        OSError: for a PNG, whose EXIF can sit after the pixels, Pillow decodes the picture to find it, so a
            damaged picture fails here (the caller turns it into a refusal).
    """
    try:
        value = image.getexif().get(ORIENTATION_TAG, 1)
    except (SyntaxError, ValueError, TypeError):  # damaged EXIF is not a reason to refuse the picture
        return 1
    return int(value) if isinstance(value, int) and 1 <= value <= 8 else 1


def _displayable(image: Image.Image) -> Image.Image:
    """Convert an image to a mode a thumbnail can be saved in (RGB, or RGBA when it has transparency).

    Args:
        image: the decoded image.

    Returns:
        An ``RGB`` or ``RGBA`` image; 16-bit and float images are scaled to 8 bits.
    """
    if image.mode in SIXTEEN_BIT or image.mode in {"I", "F"}:
        values = np.asarray(image, dtype=np.float64)
        low, high = float(values.min()), float(values.max())
        if image.mode in SIXTEEN_BIT:
            low, high = 0.0, 65535.0
        scale = 255.0 / (high - low) if high > low else 0.0
        return Image.fromarray(((values - low) * scale).clip(0, 255).astype(np.uint8)).convert("RGB")
    if image.mode in {"RGBA", "LA", "La", "PA", "RGBa"} or "transparency" in image.info:
        return image.convert("RGBA")
    return image.convert("RGB")


def _write_thumbnail(image: Image.Image, target: Path) -> None:
    """Decode an opened image and write its thumbnail atomically.

    Args:
        image: the opened image (decoding happens here).
        target: the WebP file to write.

    Raises:
        DiskFull: if the disk has no space left.
        WriteFailed: if the thumbnail cannot be written for another reason.
    """
    orientation = _orientation(image)
    if image.format == "JPEG":
        image.draft(None, (THUMB_SIZE, THUMB_SIZE))  # the decoder skips pixels it would throw away
    image.load()
    small = _displayable(image)
    factor = max(1, max(small.size) // (THUMB_SIZE * 2))
    if factor > 1:
        small = small.reduce(factor)
    if orientation in UPRIGHT:
        small = small.transpose(UPRIGHT[orientation])
    small.thumbnail((THUMB_SIZE, THUMB_SIZE), Image.Resampling.LANCZOS)
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temp_name = tempfile.mkstemp(dir=target.parent, prefix=f"{target.name}.", suffix=".tmp")
    temp = Path(temp_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            small.save(handle, "WEBP", quality=THUMB_QUALITY, method=THUMB_METHOD)
        replace_file(temp, target)
    except OSError as error:
        temp.unlink(missing_ok=True)
        if error.errno == errno.ENOSPC:
            raise DiskFull(target) from error
        raise WriteFailed(target) from error
    except BaseException:
        temp.unlink(missing_ok=True)
        raise
