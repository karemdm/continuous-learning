"""Random training views of the box and instance fine-tunings (DETR families and Mask R-CNN).

``params.augmentation`` picks the level, as in the classification fine-tuning:

- ``none``: the image as it is;
- ``light`` (the default): a mirror left to right half of the time, a random crop that keeps 80 to 100 %
  of each side, and brightness and contrast changed by up to 15 %;
- ``strong``: a crop that keeps 60 to 100 % of each side, and brightness, contrast and saturation changed
  by up to 30 %.

``params.rotations`` (images with no right side up: aerial views, cells, parts) adds, at any level, a turn
by a multiple of 90 degrees and a mirror top to bottom half of the time.

The crop moves the objects with the image: a box is clipped to the crop and kept when at least
``KEEP_AREA`` of its area is still inside; a mask is cropped with the image and kept on the same rule. When
a crop would leave no object of an image that has some, the view is made again without the crop. The crop
is not resized: the network squashes or resizes its input as it does for any image.
"""

from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from PIL import Image, ImageEnhance

LEVELS = ("none", "light", "strong")
KEEP_AREA = 0.4  # the share of the area of an object that must stay inside the crop


@dataclass(frozen=True)
class Level:
    """How far a level changes an image.

    Attributes:
        side: the smallest share of each side the crop keeps (1: no crop).
        light: the most change of brightness and contrast, as a share.
        colour: the most change of saturation, as a share.
        mirror: mirror left to right half of the time.
    """

    side: float
    light: float
    colour: float
    mirror: bool


SETTINGS = {
    "none": Level(1.0, 0.0, 0.0, False),
    "light": Level(0.8, 0.15, 0.0, True),
    "strong": Level(0.6, 0.3, 0.3, True),
}


@dataclass(frozen=True)
class View:
    """One random view of a training image.

    Attributes:
        crop: the kept part, ``x0, y0, x1, y1`` as shares of the width and the height.
        mirror: mirror left to right after the crop.
        flip: mirror top to bottom after the crop.
        turns: counter-clockwise turns by 90 degrees, after the mirrors.
        factors: brightness, contrast and saturation (1: unchanged).
    """

    crop: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)
    mirror: bool = False
    flip: bool = False
    turns: int = 0
    factors: tuple[float, float, float] = (1.0, 1.0, 1.0)


def level_of(params: dict[str, Any]) -> str:
    """Read the level of the job.

    Args:
        params: the parameters of the job.

    Returns:
        ``none``, ``light`` or ``strong`` (``light`` when the value is missing or unknown).
    """
    level = str(params.get("augmentation", "light"))
    return level if level in LEVELS else "light"


def draw(rng: np.random.Generator, level: str, rotations: bool) -> View:
    """Draw one random view.

    Args:
        rng: the random generator of the epoch.
        level: ``none``, ``light`` or ``strong``.
        rotations: also turn by 90 degrees and mirror top to bottom.

    Returns:
        The view (the identity for ``none`` without rotations).
    """
    setting = SETTINGS[level]
    crop = (0.0, 0.0, 1.0, 1.0)
    if setting.side < 1.0:
        width, height = (float(rng.uniform(setting.side, 1.0)) for _ in range(2))
        left, top = float(rng.uniform(0.0, 1.0 - width)), float(rng.uniform(0.0, 1.0 - height))
        crop = (left, top, left + width, top + height)
    mirror = setting.mirror and bool(rng.random() < 0.5)
    flip, turns = (bool(rng.random() < 0.5), int(rng.integers(0, 4))) if rotations else (False, 0)
    factors = (
        float(rng.uniform(1.0 - setting.light, 1.0 + setting.light)),
        float(rng.uniform(1.0 - setting.light, 1.0 + setting.light)),
        float(rng.uniform(1.0 - setting.colour, 1.0 + setting.colour)),
    )
    return View(crop, mirror, flip, turns, factors)


def pixel_crop(view: View, size: tuple[int, int]) -> tuple[int, int, int, int]:
    """Give the crop of a view in pixels.

    Args:
        view: the view.
        size: ``(width, height)`` of the image.

    Returns:
        ``left, top, right, bottom``, at least one pixel wide and high.
    """
    width, height = size
    left, top = int(view.crop[0] * width), int(view.crop[1] * height)
    right = max(left + 1, min(width, int(round(view.crop[2] * width))))
    bottom = max(top + 1, min(height, int(round(view.crop[3] * height))))
    return left, top, right, bottom


def apply_image(image: Image.Image, view: View) -> Image.Image:
    """Make the view of an RGB image.

    Args:
        image: the decoded image.
        view: the view.

    Returns:
        The cropped, mirrored, turned and recoloured image.
    """
    if view.crop != (0.0, 0.0, 1.0, 1.0):
        image = image.crop(pixel_crop(view, image.size))
    if view.mirror:
        image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if view.flip:
        image = image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    for _ in range(view.turns):
        image = image.transpose(Image.Transpose.ROTATE_90)
    brightness, contrast, saturation = view.factors
    if brightness != 1.0:
        image = ImageEnhance.Brightness(image).enhance(brightness)
    if contrast != 1.0:
        image = ImageEnhance.Contrast(image).enhance(contrast)
    if saturation != 1.0:
        image = ImageEnhance.Color(image).enhance(saturation)
    return image


def apply_boxes(boxes: np.ndarray, view: View, size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Move relative ``x, y, w, h`` boxes with the view.

    Args:
        boxes: ``(n, 4)`` shares of the width and the height of the image.
        view: the view.
        size: ``(width, height)`` of the image.

    Returns:
        The kept boxes, relative to the view, and which of the ``n`` boxes are kept.
    """
    left, top, right, bottom = pixel_crop(view, size)
    width, height = size
    x0, y0 = left / width, top / height
    span_x, span_y = (right - left) / width, (bottom - top) / height
    corners = boxes.astype(np.float32).reshape(-1, 4).copy()
    corners[:, 2:] += corners[:, :2]
    area = np.prod(corners[:, 2:] - corners[:, :2], axis=1)
    corners[:, [0, 2]] = np.clip((corners[:, [0, 2]] - x0) / span_x, 0.0, 1.0)
    corners[:, [1, 3]] = np.clip((corners[:, [1, 3]] - y0) / span_y, 0.0, 1.0)
    inside = np.prod(corners[:, 2:] - corners[:, :2], axis=1) * span_x * span_y
    keep = (inside > 0) & (inside >= KEEP_AREA * area)
    corners = corners[keep]
    if view.mirror:
        corners[:, [0, 2]] = 1.0 - corners[:, [2, 0]]
    if view.flip:
        corners[:, [1, 3]] = 1.0 - corners[:, [3, 1]]
    for _ in range(view.turns):
        corners = np.stack([corners[:, 1], 1.0 - corners[:, 2], corners[:, 3], 1.0 - corners[:, 0]], axis=1)
    corners[:, 2:] -= corners[:, :2]
    return corners.astype(np.float32).reshape(-1, 4), keep


def apply_masks(masks: np.ndarray, view: View) -> tuple[np.ndarray, np.ndarray]:
    """Move ``(n, h, w)`` object masks with the view.

    Args:
        masks: the masks, the size of the image.
        view: the view.

    Returns:
        The kept masks, the size of the view, and which of the ``n`` masks are kept.
    """
    left, top, right, bottom = pixel_crop(view, (masks.shape[2], masks.shape[1]))
    area = masks.reshape(len(masks), -1).sum(axis=1)
    cropped = masks[:, top:bottom, left:right]
    inside = cropped.reshape(len(masks), -1).sum(axis=1)
    keep = (inside > 0) & (inside >= KEEP_AREA * area)
    cropped = cropped[keep]
    if view.mirror:
        cropped = cropped[:, :, ::-1]
    if view.flip:
        cropped = cropped[:, ::-1, :]
    cropped = np.rot90(cropped, view.turns, axes=(1, 2))
    return np.ascontiguousarray(cropped), keep


def uncropped(view: View) -> View:
    """Give the view without its crop, for an image whose objects the crop would all leave out.

    Args:
        view: the view.

    Returns:
        The same mirrors, turns and colours on the whole image.
    """
    return replace(view, crop=(0.0, 0.0, 1.0, 1.0))


def augment_boxes(
    image: Image.Image,
    boxes: np.ndarray,
    labels: np.ndarray,
    rng: np.random.Generator,
    params: dict[str, Any],
) -> tuple[Image.Image, np.ndarray, np.ndarray]:
    """Draw a view of an image with boxes and move the boxes along.

    Args:
        image: the decoded image.
        boxes: relative ``x, y, w, h``.
        labels: the class of each box.
        rng: the random generator of the epoch.
        params: the parameters of the job (``augmentation``, ``rotations``).

    Returns:
        The view, its boxes (relative ``x, y, w, h``) and their classes.
    """
    view = draw(rng, level_of(params), bool(params.get("rotations")))
    moved, keep = apply_boxes(boxes, view, image.size)
    if len(boxes) and not keep.any():
        view = uncropped(view)
        moved, keep = apply_boxes(boxes, view, image.size)
    return apply_image(image, view), moved, labels[keep]


def augment_masks(
    image: Image.Image,
    masks: np.ndarray,
    labels: np.ndarray,
    rng: np.random.Generator,
    params: dict[str, Any],
) -> tuple[Image.Image, np.ndarray, np.ndarray]:
    """Draw a view of an image with object masks and move the masks along.

    Args:
        image: the decoded image.
        masks: ``(n, h, w)``, the size of the image.
        labels: the class of each mask.
        rng: the random generator of the epoch.
        params: the parameters of the job (``augmentation``, ``rotations``).

    Returns:
        The view, its masks (the size of the view) and their classes.
    """
    view = draw(rng, level_of(params), bool(params.get("rotations")))
    moved, keep = apply_masks(masks, view)
    if len(masks) and not keep.any():
        view = uncropped(view)
        moved, keep = apply_masks(masks, view)
    return apply_image(image, view), moved, labels[keep]
