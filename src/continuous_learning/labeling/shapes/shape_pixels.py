"""The pixels a client sends for a mask: run-length or a base64 PNG, checked against the kind of the shape."""

import base64
import binascii
from typing import Any, Protocol

from continuous_learning.core.errors_labels import MaskInvalid, ShapeInvalid
from continuous_learning.labeling.shapes.geometry import Mask
from continuous_learning.labeling.shapes.mask_pixels import decode_png, rle_decode
from continuous_learning.labeling.shapes.shapes import POLYGON


class ShapePayload(Protocol):
    """What a client sends for a shape: its kind and, by kind, its vertices or its pixels."""

    @property
    def kind(self) -> str:
        """``polygon`` or ``mask``."""
        ...

    @property
    def points(self) -> Any:
        """The vertices of a polygon."""
        ...

    @property
    def holes(self) -> Any:
        """The holes of a polygon."""
        ...

    @property
    def rle(self) -> Any:
        """The run-length of a mask."""
        ...

    @property
    def png(self) -> str | None:
        """The base64 PNG of a mask."""
        ...


def shape_pixels(item: ShapePayload, index: int, width: int, height: int) -> Mask | None:
    """Read the pixels a client sent for a mask.

    Args:
        item: the shape as sent.
        index: its position in the request.
        width: the width of the image in pixels.
        height: the height of the image in pixels.

    Returns:
        The pixels, or None for a polygon or a mask that keeps its stored file.

    Raises:
        ShapeInvalid: if a polygon carries pixels or a mask carries vertices or both ``rle`` and ``png``.
        MaskInvalid: if the pixels cannot be read or are not of the size of the image.
        MaskTooLarge: if the PNG is too large.
    """
    if item.kind == POLYGON:
        if item.rle is not None or item.png is not None or item.points is None:
            raise ShapeInvalid(index)
        return None
    if item.points is not None or item.holes or (item.rle is not None and item.png is not None):
        raise ShapeInvalid(index)
    if item.rle is not None:
        return rle_decode(item.rle, width, height, index)
    if item.png is None:
        return None
    try:
        data = base64.b64decode(item.png, validate=True)
    except (binascii.Error, ValueError) as error:
        raise MaskInvalid(index) from error
    return decode_png(data, width, height, index)
