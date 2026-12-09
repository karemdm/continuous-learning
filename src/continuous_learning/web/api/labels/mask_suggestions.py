"""The suggested masks and regions of an image as the review screen reads them, and the pixels of an answer.

``GET .../suggestions/{image_id}`` gives, for the segmentation type, ``masks`` (one entry per suggestion, in
review order, without pixels) and the PNG of each suggestion is served by
``GET .../suggestions/{image_id}/masks/{suggestion_id}.png``. A person who edits the pixels of a suggestion
sends them back as a base64 PNG in the answer (``decoded_pixels``).
"""

import base64
import binascii
from pathlib import Path

from pydantic import BaseModel

from continuous_learning.core.errors_labels import MaskInvalid
from continuous_learning.core.errors_ml import NoSuggestion
from continuous_learning.core.errors_projects import DamagedFile
from continuous_learning.labeling.classes.records import LabelRecord
from continuous_learning.labeling.shapes.geometry import Mask
from continuous_learning.labeling.shapes.mask_files import resolve
from continuous_learning.labeling.shapes.mask_pixels import decode_png
from continuous_learning.labeling.shapes.mask_review import KINDS, standing_mask_rejections
from continuous_learning.ml.versions.models import read_card


class MaskSuggestionOut(BaseModel):
    """One suggested mask or region of ``GET .../suggestions/{image_id}`` (never a label until answered).

    ``kind`` is ``mask`` (one object) or ``region`` (the pixels of a class, one unit). ``bbox`` and
    ``area`` are relative to the image; the level is a word, never a number (``score`` only orders and
    filters). ``check`` is true for a suggestion a version found on an image a person marked as having no
    object: accepting it takes that mark off.
    """

    id: str
    kind: str
    class_id: str
    bbox: list[float]
    area: float
    score: float
    level: str
    check: bool = False


def held_back(record: LabelRecord, include_reference: bool) -> bool:
    """Tell whether the suggestions of an image stay hidden: it is kept to measure and nobody has seen it.

    Args:
        record: the label of the image.
        include_reference: True to give the suggestions of such an image anyway.

    Returns:
        True when the reference rule keeps the suggestions out.
    """
    reference = record.reference
    return not include_reference and reference is not None and reference.seen_at is None


def live_masks(record: LabelRecord, include_reference: bool = False) -> list[MaskSuggestionOut]:
    """Give the suggested masks and regions of an image that wait for an answer, in review order.

    Args:
        record: the label of the image in the segmentation type.
        include_reference: True to give the suggestions of an image whose reference no person has seen.

    Returns:
        The suggestions; none for an image kept to measure that nobody has seen.
    """
    if held_back(record, include_reference):
        return []
    return [
        MaskSuggestionOut(
            id=str(item["id"]),
            kind=str(item["kind"]),
            class_id=str(item["class"]),
            bbox=[float(value) for value in item["bbox"]],
            area=float(item["area"]),
            score=float(item["score"]),
            level=str(item["level"]),
            check=bool(item.get("check")),
        )
        for item in record.suggestions
        if item.get("kind") in KINDS
    ]


def rejected_count(record: LabelRecord) -> int:
    """Count the rejected masks and regions of an image that still weigh (not forgotten).

    Args:
        record: the label of the image in the segmentation type.

    Returns:
        The number of rejections of both kinds.
    """
    return sum(len(standing_mask_rejections(record.rejected_suggestions, kind)) for kind in KINDS)


def provides_scores_of(project_dir: Path, record: LabelRecord) -> bool | None:
    """Tell whether the version that wrote the suggestions gives real scores.

    Args:
        project_dir: the project folder.
        record: the label of the image in the segmentation type.

    Returns:
        The ``provides_scores`` of the card of the version of the first suggestion, or None when the image has
        no suggestion or the card cannot be read.
    """
    first = next((item for item in record.suggestions if item.get("kind") in KINDS), None)
    if first is None or not isinstance(first.get("model"), int):
        return None
    return version_gives_scores(project_dir, int(first["model"]))


def version_gives_scores(project_dir: Path, number: int | None) -> bool | None:
    """Tell whether a version of segmentation gives real scores (a soft mask) or only hard masks.

    Args:
        project_dir: the project folder.
        number: the version, or None.

    Returns:
        The ``provides_scores`` of its card, or None without a version or when the card cannot be read.
    """
    if number is None:
        return None
    try:
        found = read_card(project_dir, number).get("provides_scores")
    except (DamagedFile, OSError):
        return None
    return found if isinstance(found, bool) else None


def suggestion_png(
    project_dir: Path, record: LabelRecord, suggestion_id: str, include_reference: bool = False
) -> Path:
    """Give the PNG file of a live suggested mask or region of an image.

    Args:
        project_dir: the project folder.
        record: the label of the image in the segmentation type.
        suggestion_id: the id of the suggestion.
        include_reference: True to serve the pixels of an image kept to measure that nobody has seen.

    Returns:
        The file.

    Raises:
        NoSuggestion: if the image has no such live suggestion (or it is held back by the reference rule).
        DamagedFile: if the file is missing.
    """
    found = next(
        (
            item
            for item in record.suggestions
            if item.get("id") == suggestion_id and item.get("kind") in KINDS
        ),
        None,
    )
    if found is None or held_back(record, include_reference):
        raise NoSuggestion(record.image_id)
    path = resolve(project_dir, record.image_id, str(found.get("png", "")))
    if path is None or not path.is_file():
        raise DamagedFile(path or project_dir)
    return path


def decoded_pixels(png: str, width: int, height: int) -> Mask:
    """Read the pixels a person edited from their base64 PNG.

    Args:
        png: the PNG of the size of the image, in base64.
        width: the width of the image in pixels.
        height: the height of the image in pixels.

    Returns:
        ``(height, width)`` booleans.

    Raises:
        MaskInvalid: if the text is not base64 or the PNG is not a mask of the size of the image.
        MaskTooLarge: if the PNG is too large.
    """
    try:
        data = base64.b64decode(png, validate=True)
    except (binascii.Error, ValueError) as error:
        raise MaskInvalid(0) from error
    return decode_png(data, width, height)
