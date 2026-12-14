"""The Likely level a person chose on the coverage curve of a version, kept as a setting of the version.

Evaluate draws the coverage curve (``coverage.py``) and a person picks a level on it ("Use this level for
the next round"). The choice is written next to the card (``likely_level.json``), and ``models.read_card``
shows it as ``likely_choice``; Train and Label review show it. Choosing creates nothing by itself: no job,
no version, no suggestion is written and no version becomes current.

A choice is always one of the levels of the curve with enough answers (``enough``), so what it says (how many
images are Likely and how many of them are right, with the interval) was measured, never extrapolated.
"""

import math
from collections.abc import Sequence
from pathlib import Path

from continuous_learning.core.errors_ml import CoverageNotAvailable
from continuous_learning.core.storage import JsonObject, utc_now, write_json
from continuous_learning.ml.measure.measure import MEASURED
from continuous_learning.ml.versions.models import FORMAT_VERSION, LIKELY_FILE, version_dir

TOLERANCE = 1e-6  # a level sent back by the page matches a level of the curve within this


def choice_row(found: JsonObject, level: float, number: int) -> JsonObject:
    """Find the row of the curve a level stands for.

    Args:
        found: ``coverage_read.version_coverage``.
        level: the level chosen.
        number: the version.

    Returns:
        The row of the curve at that level.

    Raises:
        CoverageNotAvailable: ``not_enough_data`` when the curve was not drawn, ``level`` when the level is
            not one of its levels with enough answers.
    """
    if found.get("status") != MEASURED:
        raise CoverageNotAvailable(number, "not_enough_data")
    curve = found.get("curve")
    rows: Sequence[JsonObject] = curve if isinstance(curve, list) else []
    for row in rows:
        if row.get("enough") and math.isclose(float(row["level"]), level, abs_tol=TOLERANCE):
            return row
    raise CoverageNotAvailable(number, "level")


def make_choice(found: JsonObject, row: JsonObject, target: float | None) -> JsonObject:
    """Describe a choice as it is kept.

    Args:
        found: the coverage the row comes from.
        row: the row chosen.
        target: the share of right answers that was asked for, or None.

    Returns:
        ``{level, target, n, coverage, accuracy, measured, chosen_at}``: ``measured`` is the number of images
        kept to measure the curve was drawn on.
    """
    return {
        "level": row["level"],
        "target": target,
        "n": row["n"],
        "coverage": row["coverage"],
        "accuracy": row["accuracy"],
        "measured": found["n"],
        "chosen_at": utc_now(),
    }


def write_choice(project_dir: Path, number: int, choice: JsonObject) -> None:
    """Keep the chosen level of a version.

    Args:
        project_dir: the project folder.
        number: the version (its folder exists).
        choice: ``make_choice``.
    """
    write_json(
        version_dir(project_dir, number) / LIKELY_FILE, {"format_version": FORMAT_VERSION, "choice": choice}
    )


def clear_choice(project_dir: Path, number: int) -> bool:
    """Forget the chosen level of a version: it goes back to its own level.

    Args:
        project_dir: the project folder.
        number: the version.

    Returns:
        Whether a choice was kept.
    """
    path = version_dir(project_dir, number) / LIKELY_FILE
    if not path.is_file():
        return False
    path.unlink()
    return True
