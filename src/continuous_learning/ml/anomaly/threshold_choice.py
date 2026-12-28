"""The threshold of an anomaly version chosen by what it should catch: defects found or false alarms.

A person says what matters in Evaluate: **catch at least N% of the defect images** (``defects``) or **flag
at most N% of the Normal images** (``false_alarms``). The preview is read from the image scores the version
kept (``reference_scores.json``), so no model runs: the threshold that does it on the images kept to measure,
with the defects it finds and the Normal images it flags at that threshold, each with its 95% Wilson interval
(``share``).

"Use this threshold" keeps the choice next to the card (``threshold.json``) and ``models.read_card`` shows it
as ``threshold_choice``. Choosing creates nothing by itself: no job, no suggestion, and no version becomes
current. The choice is kept as a goal and a target, never as a raw score (a score of one version means nothing
for the next one). The next anomaly version of the type turns the goal chosen last into its own threshold on
its own images kept to measure (``threshold_used``), and its card says which threshold it used
(``threshold_level``). Its shares at that threshold are then counted with cross-fitting (``crossfit_at``,
``ml/measure/crossfit.py``): each image is counted with a threshold the goal chose on the other images kept to
measure, never on the threshold it helped to choose.

Only the images kept to measure count, as in Measure: an image nearly the same as an example of the version is
left out. Below ``FLOOR_PER_SIDE`` images on either side there is no preview.
"""

import math
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from continuous_learning.core.errors import AppError
from continuous_learning.core.errors_ml import CoverageNotAvailable
from continuous_learning.core.storage import JsonObject, read_json, utc_now, write_json
from continuous_learning.data.groups import kept_apart
from continuous_learning.labeling.classes.label_index import LabelEntry
from continuous_learning.ml.anomaly.anomaly import FLOOR_PER_SIDE
from continuous_learning.ml.anomaly.compare_anomaly import read_reference_scores
from continuous_learning.ml.anomaly.scores import share
from continuous_learning.ml.measure.compare import examples_of
from continuous_learning.ml.measure.coverage_read import measured_entries
from continuous_learning.ml.measure.crossfit import CROSS_FITTED, FOLDS, split
from continuous_learning.ml.versions.models import FORMAT_VERSION, THRESHOLD_FILE, numbers, version_dir

DEFECTS = "defects"  # catch at least the target share of the defect images
FALSE_ALARMS = "false_alarms"  # flag at most the target share of the Normal images
GOALS = (DEFECTS, FALSE_ALARMS)
TARGET = "target"  # the threshold of a version came from a goal chosen on an earlier one
OWN = "own"  # the threshold the version chose from its Normal examples
EPSILON = 1e-9  # a share times a count within this of a whole number is that number

Sides = tuple[np.ndarray, np.ndarray]


def sides_of(kept: Mapping[str, float], reference: Mapping[str, str], normal: str) -> Sides:
    """Take the score of each measured image and whether it is a defect image.

    Args:
        kept: image id to image score.
        reference: image id to reference class.
        normal: the id of the reserved Normal class.

    Returns:
        The finite scores (float64) and the matching defect flags (bool).
    """
    ids = [i for i in reference if i in kept and math.isfinite(float(kept[i]))]
    scores = np.asarray([float(kept[i]) for i in ids], dtype=np.float64)
    return scores, np.asarray([reference[i] != normal for i in ids], dtype=bool)


def enough(sides: Sides) -> bool:
    """Say whether both sides reach the floor of the measure.

    Args:
        sides: ``sides_of``.

    Returns:
        Whether there are ``FLOOR_PER_SIDE`` defect images and as many Normal images.
    """
    defects = int(sides[1].sum())
    return defects >= FLOOR_PER_SIDE and sides[1].size - defects >= FLOOR_PER_SIDE


def just_below(value: float, scores: np.ndarray) -> float:
    """Give a threshold that keeps ``value`` above it and nothing else that was below it.

    Args:
        value: the lowest score that must stay above the threshold.
        scores: every score.

    Returns:
        Halfway to the next lower score (that score itself when they are a rounding apart), or the next
        float below ``value`` when no score is lower.
    """
    lower = scores[scores < value]
    if not lower.size:
        return float(np.nextafter(value, -np.inf))
    middle = float((value + lower.max()) / 2)
    return middle if middle < value else float(lower.max())  # two scores a rounding apart


def threshold_for(sides: Sides, goal: str, target: float) -> float | None:
    """Find the highest threshold that meets a goal on the images kept to measure (a score above is flagged).

    Args:
        sides: ``sides_of``.
        goal: ``defects`` (catch at least ``target`` of the defect images) or ``false_alarms`` (flag at most
            ``target`` of the Normal images).
        target: the share, from 0 to 1.

    Returns:
        The threshold, or None when the side the goal counts is empty.
    """
    scores, abnormal = sides
    side = np.sort(scores[abnormal] if goal == DEFECTS else scores[~abnormal])[::-1]
    if side.size == 0:
        return None
    if goal == DEFECTS:
        caught = min(max(1, math.ceil(target * side.size - EPSILON)), side.size)
        return just_below(float(side[caught - 1]), scores)
    allowed = math.floor(target * side.size + EPSILON)
    return float(side[allowed]) if allowed < side.size else just_below(float(scores.min()), scores)


def at(sides: Sides, threshold: float) -> JsonObject:
    """Count what a threshold catches on the images kept to measure.

    Args:
        sides: ``sides_of``.
        threshold: the threshold.

    Returns:
        ``{defects_found, normal_flagged}``, each a ``share``.
    """
    scores, abnormal = sides
    above = scores > threshold
    return {
        "defects_found": share(int((above & abnormal).sum()), int(abnormal.sum())),
        "normal_flagged": share(int((above & ~abnormal).sum()), int((~abnormal).sum())),
    }


def roc(sides: Sides) -> JsonObject:
    """Give the ROC curve of the images kept to measure: what every threshold between two scores catches.

    Args:
        sides: ``sides_of``, with images on both sides.

    Returns:
        ``{flagged, found}``: the share of the Normal images flagged and of the defect images found, from
        ``(0, 0)`` (above every score) to ``(1, 1)`` (below every score), one point per distinct score.
    """
    scores, abnormal = sides
    order = np.argsort(-scores, kind="stable")
    ranked, hits = scores[order], abnormal[order]
    last = np.r_[np.flatnonzero(np.diff(ranked) != 0), ranked.size - 1]  # the last image of each score
    found = np.cumsum(hits)[last] / max(1, int(hits.sum()))
    flagged = np.cumsum(~hits)[last] / max(1, int((~hits).sum()))
    return {
        "flagged": [0.0, *(round(float(value), 4) for value in flagged)],
        "found": [0.0, *(round(float(value), 4) for value in found)],
    }


def crossfit_at(sides: Sides, groups: Sequence[str], goal: str, target: float) -> JsonObject:
    """Count the shares of a goal with cross-fitting: each image by a threshold chosen without it.

    Args:
        sides: ``sides_of`` the images kept to measure, with ``enough`` images on both sides.
        groups: the physical part of each image, kept whole in a part of the split.
        goal: ``defects`` or ``false_alarms``.
        target: the share, from 0 to 1.

    Returns:
        ``at`` counted part by part, with ``counted`` ``cross_fitted`` and ``folds``.
    """
    scores, abnormal = sides
    part = split(groups, abnormal)
    above = np.zeros(scores.size, dtype=bool)
    for held in range(FOLDS):
        rows = part == held
        threshold = threshold_for((scores[~rows], abnormal[~rows]), goal, target)
        if threshold is not None:  # the split leaves both sides in every training part
            above[rows] = scores[rows] > threshold
    return {
        "defects_found": share(int((above & abnormal).sum()), int(abnormal.sum())),
        "normal_flagged": share(int((above & ~abnormal).sum()), int((~abnormal).sum())),
        "counted": CROSS_FITTED,
        "folds": FOLDS,
    }


def counted_apart(
    measure: JsonObject,
    level: JsonObject | None,
    measured: tuple[Mapping[str, float], Mapping[str, str]],
    normal: str,
    parts: Mapping[str, str],
) -> None:
    """Count the shares at a threshold that came from a goal with cross-fitting, in place.

    A threshold the version chose from its Normal examples never saw the images kept to measure, so its shares
    stay as counted.

    Args:
        measure: the measure of the version (``measure_anomaly``); its ``at_threshold`` is replaced.
        level: the ``threshold_level`` of the version, or None.
        measured: the score of each measured image and its reference class.
        normal: the id of the reserved Normal class.
        parts: image id to physical part.
    """
    if not level or level.get("source") != TARGET or "at_threshold" not in measure:
        return
    scores, reference = measured
    sides = sides_of(scores, reference, normal)
    groups = [parts.get(i, i) for i in reference if i in scores and math.isfinite(float(scores[i]))]
    measure["at_threshold"] = crossfit_at(sides, groups, str(level["goal"]), float(level["target"]))


def preview(sides: Sides, goal: str, target: float) -> JsonObject:
    """Preview a goal on the images kept to measure.

    Args:
        sides: ``sides_of``, with enough images on both sides.
        goal: ``defects`` or ``false_alarms``.
        target: the share, from 0 to 1.

    Returns:
        ``{goal, target, threshold, defects_found, normal_flagged}``.
    """
    threshold = threshold_for(sides, goal, target)
    shares = at(sides, threshold) if threshold is not None else {}
    return {"goal": goal, "target": target, "threshold": threshold, **shares}


def version_sides(
    project_dir: Path,
    number: int,
    entries: Mapping[str, LabelEntry | None],
    near: Mapping[str, str],
    normal: str,
) -> tuple[Sides, int]:
    """Read the scores a version kept on its images kept to measure.

    Args:
        project_dir: the project folder.
        number: the version.
        entries: image id to label index entry.
        near: image id to near-duplicate group.
        normal: the id of the reserved Normal class.

    Returns:
        ``sides_of`` and how many images were left out as nearly the same as an example.

    Raises:
        CoverageNotAvailable: ``answers_not_kept`` when the version kept no scores.
    """
    kept, left_out = kept_apart(entries, examples_of(project_dir, (number,)), near)
    scores = read_reference_scores(project_dir, number)
    if scores is None:
        raise CoverageNotAvailable(number, "answers_not_kept")
    return sides_of(scores, measured_entries(kept), normal), left_out


def make_choice(found: JsonObject, measured: int) -> JsonObject:
    """Describe a choice as it is kept.

    Args:
        found: ``preview`` of a goal that has a threshold.
        measured: how many images kept to measure it was previewed on.

    Returns:
        The preview with ``measured`` and ``chosen_at``.
    """
    return {**found, "measured": measured, "chosen_at": utc_now()}


def write_choice(project_dir: Path, number: int, choice: JsonObject) -> None:
    """Keep the chosen threshold of a version.

    Args:
        project_dir: the project folder.
        number: the version (its folder exists).
        choice: ``make_choice``.
    """
    write_json(
        version_dir(project_dir, number) / THRESHOLD_FILE,
        {"format_version": FORMAT_VERSION, "choice": choice},
    )


def clear_choice(project_dir: Path, number: int) -> bool:
    """Forget the chosen threshold of a version.

    Args:
        project_dir: the project folder.
        number: the version.

    Returns:
        Whether a choice was kept.
    """
    path = version_dir(project_dir, number) / THRESHOLD_FILE
    if not path.is_file():
        return False
    path.unlink()
    return True


def saved_goal(project_dir: Path) -> JsonObject | None:
    """Find the goal chosen last on a version of the project.

    Args:
        project_dir: the project folder (only the anomaly type keeps a threshold choice).

    Returns:
        ``{goal, target, model}`` of the choice made last, or None when no version has one.
    """
    found: JsonObject | None = None
    for number in numbers(project_dir):
        path = version_dir(project_dir, number) / THRESHOLD_FILE
        if not path.is_file():
            continue
        try:
            choice = read_json(path, FORMAT_VERSION)["choice"]
        except (AppError, KeyError, TypeError, ValueError):
            continue
        if choice.get("goal") in GOALS and (found is None or str(choice["chosen_at"]) >= found["chosen_at"]):
            found = {"goal": choice["goal"], "target": float(choice["target"]), "model": number}
            found["chosen_at"] = str(choice["chosen_at"])
    return None if found is None else {key: found[key] for key in ("goal", "target", "model")}


def threshold_used(saved: JsonObject | None, sides: Sides) -> tuple[float | None, JsonObject | None]:
    """Turn the goal chosen last into the threshold of a new version, on its own images kept to measure.

    Args:
        saved: ``saved_goal``, or None.
        sides: ``sides_of`` the new version.

    Returns:
        The threshold to use (None: the version keeps its own) and what the card keeps as ``threshold_level``
        (None without a goal): ``source`` ``target`` with the goal, or ``own`` with ``reason``
        ``not_enough_data``.
    """
    if saved is None:
        return None, None
    if not enough(sides):
        return None, {**saved, "source": OWN, "reason": "not_enough_data"}
    return threshold_for(sides, str(saved["goal"]), float(saved["target"])), {**saved, "source": TARGET}
