"""The pixels of a mask: overlap, run-length (COCO RLE), 1-bit PNG, the name of its file and its extent.

Run-length is the uncompressed RLE of COCO: ``{"size": [height, width], "counts": [...]}``, runs over the
pixels in column-major order, starting with a run of background (0 when the first pixel is set).
"""

import hashlib
import io
from collections.abc import Mapping, Sequence

import numpy as np
from PIL import Image, UnidentifiedImageError

from continuous_learning.core.errors_labels import MaskInvalid, MaskTooLarge
from continuous_learning.core.storage import JsonObject
from continuous_learning.labeling.classes.constants import DIGITS
from continuous_learning.labeling.shapes.geometry import Mask

MASK_BYTES_MAX = 16 * 1024 * 1024  # a PNG sent for one mask


HASH_LENGTH = 16  # hex digits of the pixels' hash in the name of a mask file


def iou(first: Mask, second: Mask) -> float:
    """Give the intersection over union of two masks of the same size.

    Args:
        first: booleans.
        second: booleans of the same shape.

    Returns:
        The share of the union that both have; 1.0 when both are empty.
    """
    union = int(np.count_nonzero(first | second))
    if union == 0:
        return 1.0
    return int(np.count_nonzero(first & second)) / union


def rle_encode(mask: Mask) -> JsonObject:
    """Turn a mask into the uncompressed run-length of COCO.

    Args:
        mask: ``(height, width)`` booleans.

    Returns:
        ``{"size": [height, width], "counts": [...]}``, runs in column-major order, the first of background.
    """
    height, width = mask.shape
    flat = np.asarray(mask, dtype=bool).ravel(order="F")
    if not flat.size:
        return {"size": [height, width], "counts": []}
    change = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    counts = np.diff(np.concatenate(([0], change, [flat.size]))).tolist()
    if flat[0]:
        counts = [0, *counts]
    return {"size": [height, width], "counts": counts}


def rle_decode(rle: object, width: int, height: int, index: int = 0) -> Mask:
    """Read the uncompressed run-length of COCO into a mask of the image.

    Args:
        rle: ``{"size": [height, width], "counts": [...]}`` as sent.
        width: the width of the image in pixels.
        height: the height of the image in pixels.
        index: the position of the object in the request (for the error).

    Returns:
        ``(height, width)`` booleans.

    Raises:
        MaskInvalid: if the size is not the size of the image or the runs are not non-negative integers that
            add up to its pixels.
    """
    if not isinstance(rle, Mapping):
        raise MaskInvalid(index)
    size, counts = rle.get("size"), rle.get("counts")
    if not isinstance(size, Sequence) or isinstance(size, str) or list(size) != [height, width]:
        raise MaskInvalid(index)
    if not isinstance(counts, Sequence):
        raise MaskInvalid(index)
    if isinstance(counts, str) or not all(type(item) is int and item >= 0 for item in counts):
        raise MaskInvalid(index)
    if sum(counts) != width * height:
        raise MaskInvalid(index)
    values = np.zeros(len(counts), dtype=bool)
    values[1::2] = True
    decoded: Mask = np.repeat(values, counts).reshape((height, width), order="F")
    return decoded


def encode_png(mask: Mask) -> bytes:
    """Write a mask as a 1-bit PNG.

    Args:
        mask: ``(height, width)`` booleans.

    Returns:
        The bytes of the PNG.
    """
    buffer = io.BytesIO()
    Image.fromarray(np.asarray(mask, dtype=bool)).convert("1").save(buffer, format="PNG", optimize=True)
    return buffer.getvalue()


def decode_png(data: bytes, width: int, height: int, index: int = 0) -> Mask:
    """Read a PNG sent for a mask: any pixel that is not black (and not transparent) is set.

    Args:
        data: the bytes of the file.
        width: the width of the image in pixels.
        height: the height of the image in pixels.
        index: the position of the object in the request (for the error).

    Returns:
        ``(height, width)`` booleans.

    Raises:
        MaskTooLarge: if the file is larger than ``MASK_BYTES_MAX``.
        MaskInvalid: if it is not a PNG of the size of the image.
    """
    if len(data) > MASK_BYTES_MAX:
        raise MaskTooLarge(index)
    try:
        with Image.open(io.BytesIO(data)) as image:
            if image.format != "PNG" or image.size != (width, height):
                raise MaskInvalid(index)
            image.load()
            return pixels_set(image)
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as error:
        raise MaskInvalid(index) from error


def pixels_set(image: Image.Image) -> Mask:
    """Tell which pixels of an image are set: not black, and not transparent when it has transparency.

    Args:
        image: the opened image.

    Returns:
        ``(height, width)`` booleans.
    """
    if image.mode == "P":
        image = image.convert("RGBA")
    array = np.asarray(image)
    if array.ndim == 2:
        mask: Mask = array != 0
        return mask
    channels = array.shape[2]
    if channels in (2, 4):
        colour = array[:, :, : channels - 1]
        visible: Mask = (array[:, :, channels - 1] != 0) & np.any(colour != 0, axis=2)
        return visible
    lit: Mask = np.any(array != 0, axis=2)
    return lit


def mask_name(object_id: str, mask: Mask) -> str:
    """Name the PNG file of a mask: the object id and a hash of its pixels.

    Args:
        object_id: the id of the object.
        mask: its pixels.

    Returns:
        ``<object_id>-<hash>.png``; the same pixels always give the same name.
    """
    packed = np.packbits(np.asarray(mask, dtype=bool), axis=None).tobytes()
    digest = hashlib.sha256(f"{mask.shape[0]}x{mask.shape[1]}:".encode() + packed).hexdigest()
    return f"{object_id}-{digest[:HASH_LENGTH]}.png"


def mask_extent(mask: Mask) -> tuple[list[float], float]:
    """Give the box around the set pixels of a mask and the share of the image they cover.

    Args:
        mask: ``(height, width)`` booleans with at least one pixel set.

    Returns:
        ``[x, y, width, height]`` relative to the image and the area (0 to 1), rounded to 1e-6.
    """
    height, width = mask.shape
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    bbox = [
        round(int(cols[0]) / width, DIGITS),
        round(int(rows[0]) / height, DIGITS),
        round((int(cols[-1]) + 1 - int(cols[0])) / width, DIGITS),
        round((int(rows[-1]) + 1 - int(rows[0])) / height, DIGITS),
    ]
    return bbox, round(int(np.count_nonzero(mask)) / mask.size, DIGITS)
