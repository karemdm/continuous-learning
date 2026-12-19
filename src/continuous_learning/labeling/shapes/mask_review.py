"""Suggestions of kind ``mask`` and ``region``: what a segmentation model guesses for an unlabelled image.

A segmentation model writes its guesses as ``suggestions`` of the segmentation block of the label file, apart
from the polygons and masks a person made. A suggestion keeps its pixels in a 1-bit PNG of the size of the
image under ``masks/<image id>/`` (the same folder and the same pruning as the masks of a label), never inline
in the JSON::

    {"id": "s2", "kind": "mask", "class": "c003", "png": "masks/<image id>/s2-1a2b3c4d5e6f7a8b.png",
     "bbox": [0.1, 0.2, 0.3, 0.1], "area": 0.02, "score": 0.64, "level": "uncertain", "model": 4,
     "run": "j0012"}

- ``mask`` is one object of a model that gives separate objects (``instance_masks``);
- ``region`` is pixels of one class of a model that gives the class of each pixel (``region_probs``); its
  ``score`` is the mean probability inside the region.

A version writes one suggestion per connected part of each mask (``mask_parts.kept_parts``), so two separate
areas are two suggestions with their own boxes; a part of an object keeps its score, a part of a region gets
the mean probability under its own pixels.

``bbox`` and ``area`` are relative to the image. The level is ``likely`` or ``uncertain``, never shown as a
number. The suggestions of an image are ordered Uncertain first, then Likely, best score first inside a level
(``review.suggestion_rank``). A mask that overlaps a mask a person rejected on the image, of the same
class and by ``MASK_IOU`` or more, is left out until the rejection is forgotten.

A **check** (``check: true``) is a suggestion on an image a person marked as having no object (complete with
no shape, or a class marked "not here") that contradicts the mark (``contradicting_masks``), as for boxes
(``boxes/review.py``): accepting it takes the mark off, rejecting it keeps the label.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from continuous_learning.core.errors import AppError
from continuous_learning.core.errors_labels import MaskInvalid
from continuous_learning.core.storage import JsonObject
from continuous_learning.labeling.boxes.review import CHECK, SUGGESTION_PREFIX
from continuous_learning.labeling.review import suggestion_rank
from continuous_learning.labeling.shapes.geometry import Mask
from continuous_learning.labeling.shapes.mask_files import relative_path, resolve
from continuous_learning.labeling.shapes.mask_pixels import (
    decode_png,
    encode_png,
    iou,
    mask_extent,
    mask_name,
)

KIND_MASK = "mask"
KIND_REGION = "region"
KINDS = frozenset({KIND_MASK, KIND_REGION})
MASK_IOU = 0.5  # a new suggestion that overlaps a rejected mask of its class this much is left out

__all__ = [
    "KINDS",
    "KIND_MASK",
    "KIND_REGION",
    "MASK_IOU",
    "MaskGuess",
    "contradicting_masks",
    "guess_score",
    "mask_suggestions",
    "require_size",
    "standing_mask_rejections",
    "without_rejected_masks",
]


@dataclass(frozen=True)
class MaskGuess:
    """One guess of a model for an image: the pixels of an object or of a class, with its score and level.

    Attributes:
        class_id: the class id.
        mask: ``(height, width)`` booleans, the size of the image, with at least one pixel set.
        score: the confidence of the model, 0 to 1.
        level: ``likely`` or ``uncertain``.
    """

    class_id: str
    mask: Mask
    score: float
    level: str


def standing_mask_rejections(rejected: Sequence[JsonObject], kind: str) -> list[JsonObject]:
    """Give the rejected suggestions of a kind that still weigh: not forgotten.

    Args:
        rejected: the ``rejected_suggestions`` of the image.
        kind: ``mask`` or ``region``.

    Returns:
        Those rejections, oldest first.
    """
    return [item for item in rejected if item.get("kind") == kind and item.get("forgotten_at") is None]


def rejected_pixels(project_dir: Path, image_id: str, item: JsonObject, size: tuple[int, int]) -> Mask | None:
    """Read the pixels of a rejected suggestion.

    Args:
        project_dir: the folder of the project.
        image_id: the image id.
        item: the rejected suggestion.
        size: the width and height of the image in pixels.

    Returns:
        The mask, or None when its file is missing or is not a mask of the image.
    """
    path = resolve(project_dir, image_id, str(item.get("png", "")))
    if path is None:
        return None
    try:
        return decode_png(path.read_bytes(), size[0], size[1])
    except (OSError, AppError):
        return None


def without_rejected_masks(
    guesses: Sequence[MaskGuess],
    rejected: Sequence[JsonObject],
    kind: str,
    project_dir: Path,
    image_id: str,
) -> list[MaskGuess]:
    """Leave out the guesses a person already rejected on the image: same class, IoU at least ``MASK_IOU``.

    Args:
        guesses: the answer of a model for the image.
        rejected: the ``rejected_suggestions`` of the image (forgotten ones do not count).
        kind: ``mask`` or ``region``.
        project_dir: the folder of the project (the pixels of a rejection are read from it).
        image_id: the image id.

    Returns:
        The guesses left, in the same order.
    """
    standing = standing_mask_rejections(rejected, kind)
    if not standing or not guesses:
        return list(guesses)
    height, width = guesses[0].mask.shape
    pixels = [
        (str(item.get("class")), rejected_pixels(project_dir, image_id, item, (width, height)))
        for item in standing
    ]
    return [
        guess
        for guess in guesses
        if not any(
            other is not None and name == guess.class_id and iou(other, guess.mask) >= MASK_IOU
            for name, other in pixels
        )
    ]


def require_size(guesses: Sequence[MaskGuess], width: int, height: int) -> None:
    """Check that every guess of a model for an image has the size of the image.

    Args:
        guesses: the answer of a model for the image.
        width: the width of the image in pixels.
        height: the height of the image in pixels.

    Raises:
        MaskInvalid: if the mask of a guess is not ``(height, width)``; the error carries its position.
    """
    for index, guess in enumerate(guesses):
        if np.shape(guess.mask) != (height, width):
            raise MaskInvalid(index)


def guess_score(guess: MaskGuess) -> float:
    """Give the score of a guess as stored: 0 to 1, rounded to 1e-6; a score that is not a number gives 0.

    Args:
        guess: the guess.

    Returns:
        The score.
    """
    score = float(guess.score)
    return round(float(np.clip(score, 0.0, 1.0)), 6) if math.isfinite(score) else 0.0


def contradicting_masks(
    guesses: Sequence[MaskGuess], complete: bool, absent: Sequence[str]
) -> list[MaskGuess]:
    """Keep the guesses of a model that contradict the "no object" marks of an image.

    Args:
        guesses: the answer of a model for the image.
        complete: the ``complete`` mark (on an image with no shape it says there is nothing to find).
        absent: the classes marked "not here".

    Returns:
        Every guess with a pixel set when the image is marked complete, else those of a class marked absent.
    """
    return [guess for guess in guesses if guess.mask.any() and (complete or guess.class_id in absent)]


def mask_suggestions(
    guesses: Sequence[MaskGuess], image_id: str, kind: str, model: int, run: str, check: bool = False
) -> tuple[tuple[JsonObject, ...], dict[str, bytes]]:
    """Turn the answer of a model for one image into its suggestions and the PNG files they point at.

    Args:
        guesses: the guesses; a guess with no pixel set is left out.
        image_id: the image id.
        kind: ``mask`` or ``region``.
        model: the number of the version that answered.
        run: the job that computed the answer.
        check: True for guesses that contradict a "no object" mark of the image: each gets ``check: true``.

    Returns:
        The suggestions in review order, with ids ``s1``, ``s2``... in that order, and the PNG bytes by file
        name (``masks/<image id>/<name>`` is the ``png`` of the suggestion).
    """
    ordered = sorted(
        (guess for guess in guesses if guess.mask.any()),
        key=lambda guess: suggestion_rank({"level": guess.level, "score": guess_score(guess)}),
    )
    suggestions: list[JsonObject] = []
    files: dict[str, bytes] = {}
    for number, guess in enumerate(ordered, start=1):
        suggestion_id = f"{SUGGESTION_PREFIX}{number}"
        name = mask_name(suggestion_id, guess.mask)
        bbox, area = mask_extent(guess.mask)
        files[name] = encode_png(guess.mask)
        suggestions.append(
            {
                "id": suggestion_id,
                "kind": kind,
                "class": guess.class_id,
                "png": relative_path(image_id, name),
                "bbox": bbox,
                "area": area,
                "score": guess_score(guess),
                "level": guess.level,
                "model": model,
                "run": run,
                **({CHECK: True} if check else {}),
            }
        )
    return tuple(suggestions), files
