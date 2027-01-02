"""The calibration of Likely that a version of boxes keeps on its card."""

from pathlib import Path

from continuous_learning.core.errors import AppError
from continuous_learning.core.storage import JsonObject
from continuous_learning.ml.versions.models import read_card


def likely_calibration(project_dir: Path, number: int | None) -> JsonObject | None:
    """Read the calibration of Likely of a version of boxes.

    Args:
        project_dir: the project folder.
        number: the version, or None.

    Returns:
        ``{status, more_images, images_left, wrong_too_often}`` (``more_images`` and ``images_left`` None and
        ``wrong_too_often`` False when the card does not say); None without
        a version or a calibration on its card.
    """
    if number is None:
        return None
    try:
        card = read_card(project_dir, number)
    except AppError:
        return None
    found = card.get("levels", {}).get("likely")
    if not isinstance(found, dict) or not isinstance(found.get("status"), str):
        return None
    more = found.get("more_images")
    left = found.get("images_left")
    return {
        "status": found["status"],
        "more_images": more if isinstance(more, int) else None,
        "images_left": left if isinstance(left, int) else None,
        "wrong_too_often": found.get("wrong_too_often") is True,
    }
