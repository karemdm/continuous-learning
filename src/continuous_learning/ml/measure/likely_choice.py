"""The Likely level a person chose on the coverage curve of a version, kept as a setting of the version.

Evaluate draws the coverage curve (``coverage.py``) and a person picks a level on it ("Use this level for
the next round"). The choice is written next to the card (``likely_level.json``), and ``models.read_card``
shows it as ``likely_choice``; Train and Label review show it. Choosing creates nothing by itself: no job,
no version, no suggestion is written and no version becomes current. The choice is kept as a target share
right; the next version turns it into its own level when its suggestions are written (``likely_target.py``).

A choice is always one of the levels of the curve with enough answers (``enough``), so what it says (how many
images are Likely and how many of them are right, with the interval) was measured, never extrapolated.
"""

import math
from collections.abc import Sequence
from pathlib import Path

from continuous_learning.core.errors_ml import CoverageNotAvailable, LikelyLevelNotOnCurve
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
        CoverageNotAvailable: ``not_enough_data`` when the curve was not drawn or has no level with enough
            answers.
        LikelyLevelNotOnCurve: when the level is not one of its levels with enough answers (it names the
            lowest and the highest of them).
    """
    curve = found.get("curve")
    rows: Sequence[JsonObject] = curve if isinstance(curve, list) else []
    allowed = [row for row in rows if row.get("enough")]
    if found.get("status") != MEASURED or not allowed:
        raise CoverageNotAvailable(number, "not_enough_data")
    for row in allowed:
        if math.isclose(float(row["level"]), level, abs_tol=TOLERANCE):
            return row
    levels = [round(float(row["level"]), 4) for row in allowed]
    raise LikelyLevelNotOnCurve(number, min(levels), max(levels))


def target_of(row: JsonObject, target: float | None) -> float:
    """Give the share of right answers a choice keeps, the one the next version is sorted with.

    Args:
        row: the row chosen (it has enough answers, so an accuracy).
        target: the share that was asked for, or None.

    Returns:
        The share asked for or, without one, the low end of the interval of the row, rounded down to a tenth
        of a percent (the row itself still reaches it).
    """
    if target is not None:
        return target
    return math.floor(float(row["accuracy"]["low"]) * 1000) / 1000


def make_choice(found: JsonObject, row: JsonObject, target: float | None) -> JsonObject:
    """Describe a choice as it is kept.

    The level is kept as a target share right (``target``), not as a raw margin or score: the next version
    turns it into its own level on its own images kept to measure (``likely_target.py``).

    Args:
        found: the coverage the row comes from.
        row: the row chosen.
        target: the share of right answers that was asked for, or None (``target_of``).

    Returns:
        ``{level, target, n, coverage, accuracy, measured, chosen_at}``: ``measured`` is the number of images
        kept to measure the curve was drawn on. When the target was counted apart at this level (each image
        answered with the level the target gives on the other images, as the preview showed it), also
        ``cross_fitted`` with its ``n``, ``coverage`` and ``accuracy``: the counts of the images that chose
        the level are the optimistic ones.
    """
    choice: JsonObject = {
        "level": row["level"],
        "target": target_of(row, target),
        "n": row["n"],
        "coverage": row["coverage"],
        "accuracy": row["accuracy"],
        "measured": found["n"],
        "chosen_at": utc_now(),
    }
    apart = counted_apart(found, row)
    if apart is not None:
        choice["cross_fitted"] = apart
    return choice


def counted_apart(found: JsonObject, row: JsonObject) -> JsonObject | None:
    """Give the counts of the target counted apart when the row chosen is the level that reaches it.

    Args:
        found: the coverage the row comes from (``target`` with ``apart`` when it was counted apart).
        row: the row chosen.

    Returns:
        ``{n, coverage, accuracy}`` counted apart, or None when the target was not counted apart at this
        level.
    """
    asked = found.get("target")
    if not isinstance(asked, dict) or not asked.get("reachable"):
        return None
    level, apart = asked.get("level"), asked.get("apart")
    if not isinstance(level, dict) or not isinstance(apart, dict) or not apart.get("accuracy"):
        return None
    if not math.isclose(float(level["level"]), float(row["level"]), abs_tol=TOLERANCE):
        return None
    return {"n": apart["n"], "coverage": apart["coverage"], "accuracy": apart["accuracy"]}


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
