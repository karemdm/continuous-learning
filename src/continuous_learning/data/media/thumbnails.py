"""Reading an image safely and making its thumbnail.

``read_image`` is the one place that opens user files with Pillow. It refuses what cannot be an image with a
reason code (``ImageRefused``), measures the size as a person sees it (EXIF orientation applied) and, when
asked, decodes the whole picture and writes a 256 px WebP thumbnail atomically. Decoding the picture is also
what finds a truncated file, so a file is only accepted after its thumbnail was made.

Very large pictures are accepted up to ``MAX_PIXELS`` (above that the file is refused as ``image_too_large``).
A JPEG is decoded at a reduced scale (``draft``) and any other format is shrunk by an integer factor
(``reduce``) before the final resize, so a 100 MP picture needs far less memory than its full size.
"""

import re
import warnings
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import BinaryIO

from PIL import Image, UnidentifiedImageError

from continuous_learning.core.errors_data import ImageRefused
from continuous_learning.core.errors_projects import WriteFailed
from continuous_learning.core.storage import write_bytes
from continuous_learning.data.media.display import flatten, to_eight_bits

THUMB_SIZE = 256  # pixels, long side
THUMB_QUALITY = 80
THUMB_METHOD = (
    2  # WebP encoder effort (0 fastest to 6 slowest): about 4x faster than 4 for 4% bigger files at this size
)
THUMB_EXTENSION = ".webp"
SCREEN_SIZE = 2560  # pixels, long side of the screen-sized view of a bigger picture
SCREEN_QUALITY = 85
SCREEN_SUFFIX = ".screen.jpg"  # JPEG: about 30 times faster to encode than WebP for the same size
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


def screen_name(image_id: str) -> str:
    """Give the file name of the screen-sized view of an image.

    Args:
        image_id: the image id.

    Returns:
        ``<id>.screen.jpg``.
    """
    return f"{image_id}{SCREEN_SUFFIX}"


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


def read_image(
    path: Path | BinaryIO,
    thumb: Path | None = None,
    size: int = THUMB_SIZE,
    quality: int = THUMB_QUALITY,
    screen: Path | None = None,
) -> ImageInfo:
    """Check that a file is an image the program supports, measure it and optionally make its thumbnail.

    Without ``thumb`` only the header is read (fast, used for a file already validated before). With
    ``thumb`` the whole picture is decoded, which also finds a truncated or corrupted file.

    Args:
        path: the image file, or its bytes in an open binary stream.
        thumb: where to write the thumbnail, or the view (a JPEG for a ``.jpg`` name, else a WebP); written
            atomically, the folder is created, no fsync because the cache is disposable; None to skip it.
        size: the long side of that file in pixels (the thumbnail by default; ``SCREEN_SIZE`` for a view).
        quality: its quality.
        screen: where to write the screen-sized view too, from the same decoding, when the picture is bigger
            than ``SCREEN_SIZE`` (a smaller one is shown whole); only with ``thumb``.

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
                    larger = screen is not None and max(info.width, info.height) > SCREEN_SIZE
                    _write_thumbnail(image, thumb, size, quality, screen if larger else None)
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
    """Convert an image to the RGB a thumbnail is saved in.

    Args:
        image: the decoded image.

    Returns:
        An ``RGB`` image; 16-bit and float images are scaled to 8 bits by the range of their pixels
        (``display.eight_bits``) and transparent pixels show ``display.BACKGROUND`` (``display.flatten``).
    """
    return flatten(to_eight_bits(image)).convert("RGB")


def _write_thumbnail(
    image: Image.Image, target: Path, size: int, quality: int, screen: Path | None = None
) -> None:
    """Decode an opened image and write its thumbnail (or screen-sized view) atomically.

    Args:
        image: the opened image (decoding happens here).
        target: the file to write: a JPEG for a ``.jpg`` name, else a WebP.
        size: the long side in pixels.
        quality: the quality of the file.
        screen: where to write the screen-sized view first (``SCREEN_SIZE``, ``SCREEN_QUALITY``), the file
            then made from it; None for the file alone.

    Raises:
        DiskFull: if the disk has no space left.
        WriteFailed: if the thumbnail cannot be written for another reason.
    """
    orientation = _orientation(image)
    largest = size if screen is None else SCREEN_SIZE
    if image.format == "JPEG":
        image.draft(None, (largest, largest))  # the decoder skips pixels it would throw away
    image.load()
    small = _displayable(image)
    factor = max(1, max(small.size) // (largest * 2))
    if factor > 1:
        small = small.reduce(factor)  # before the turn, which then has fewer pixels to move
    if orientation in UPRIGHT:
        small = small.transpose(UPRIGHT[orientation])
    if screen is not None:
        small = _shrink(small, SCREEN_SIZE)
        _save(small, screen, SCREEN_QUALITY)
    _save(_shrink(small, size), target, quality)


def _shrink(image: Image.Image, size: int) -> Image.Image:
    """Make an image fit a square, by a quick reduction to about twice the size and then a sharp resize.

    Args:
        image: the upright 8-bit picture.
        size: the long side in pixels.

    Returns:
        A new picture (or the same one when it already fits).
    """
    factor = max(1, max(image.size) // (size * 2))
    small = image.reduce(factor) if factor > 1 else image.copy()
    small.thumbnail((size, size), Image.Resampling.LANCZOS)
    return small


def _save(image: Image.Image, target: Path, quality: int) -> None:
    """Write a picture atomically: a JPEG for a ``.jpg`` name, else a WebP.

    Args:
        image: the picture.
        target: the file.
        quality: the quality of the file.

    Raises:
        DiskFull: if the disk has no space left.
        WriteFailed: if the file cannot be written for another reason.
    """
    try:
        if target.suffix == ".jpg":
            save = partial(image.save, format="JPEG", quality=quality)
        else:
            save = partial(image.save, format="WEBP", quality=quality, method=THUMB_METHOD)
        write_bytes(target, save)
    except OSError as error:
        raise WriteFailed(target) from error
