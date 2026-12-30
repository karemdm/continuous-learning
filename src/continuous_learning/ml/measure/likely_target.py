"""The Likely level of a new version, from the target share right a person chose on an earlier one.

A person chooses a level on the coverage curve of a version in Evaluate (``likely_choice.py``). The choice is
kept as a **target share right** ("95% right"), never as a raw margin or score: a margin of one version means
nothing for the next one. When the next version is made, before its suggestions are written, the target is
turned into its **own** level with the coverage code (``coverage.py``), on its own images kept to measure: the
lowest level whose interval surely reaches the target (``coverage.lowest_reaching``). Likely, Uncertain and
Don't know are then sorted with that level, the measure and the counts of the card follow it, and the card
keeps what it used (``likely_level``):

- ``source`` ``target``: the level that reaches the target, with how many images kept to measure it answers
  as Likely and how many of them are right;
- ``source`` ``own``: the level the version calibrated on its examples, with ``reason`` ``unreachable`` when
  no level reaches the target, ``unreachable_apart`` when a level reaches it only on the images that chose it
  (counted apart, fewer than ``LIKELY_MIN_ANSWERS`` answers would be Likely), ``not_enough_data`` below the
  floor of the measure, or no reason without a target.

The choice made last (``chosen_at``) among the versions of the type is the one used. Only the images kept to
measure count, as in Measure: an image nearly the same as an example of the version is left out.

The row of the curve at the level is counted on the images that chose it, so it is optimistic. The card
also keeps ``cross_fitted`` (``crossfit_likely``) whenever a level reaches the target: each image kept to
measure is answered with the level the target gives on the other images (``ml/measure/crossfit.py``), and
``n``, ``coverage``, ``right`` and ``accuracy`` (a 95% Wilson interval, none below ``LIKELY_MIN_ANSWERS``
answers) say what to expect on new images. Without that interval the target is not surely reachable on new
images, so the version keeps its own level (``unreachable_apart``).
"""

from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np

from continuous_learning.core.errors_ml import ModelNotFound
from continuous_learning.core.storage import JsonObject
from continuous_learning.data.groups import kept_apart
from continuous_learning.labeling.classes.label_index import LabelEntry
from continuous_learning.labeling.classes.review import DONT_KNOW, LIKELY, UNCERTAIN
from continuous_learning.ml.anomaly.anomaly import Levels
from continuous_learning.ml.anomaly.scores import share
from continuous_learning.ml.embeddings.heads import LIKELY_MIN_ANSWERS, Model, Predictions
from continuous_learning.ml.measure.coverage import NEVER, coverage_curve
from continuous_learning.ml.measure.coverage_read import (
    anomaly_points,
    classes_enough,
    classification_points,
    measured_entries,
    sides_enough,
)
from continuous_learning.ml.measure.crossfit import CROSS_FITTED, FOLDS, split
from continuous_learning.ml.measure.likely_choice import TOLERANCE, target_of
from continuous_learning.ml.measure.measure import MEASURED, NOT_ENOUGH_DATA
from continuous_learning.ml.measure.measure import number as rounded
from continuous_learning.ml.versions.models import LIKELY_FILE, numbers, version_card, version_dir

TARGET = "target"  # the level reaches the target chosen
OWN = "own"  # the level the version calibrated on its examples
UNREACHABLE = "unreachable"  # no level of the version surely reaches the target
UNREACHABLE_APART = "unreachable_apart"  # a level reaches it only on the images that chose it
MARGIN_DIGITS = 4  # a suggestion keeps its margin with 4 decimals; the curve is drawn on those

Points = tuple[list[float], list[bool], list[str], list[str]]


def saved_target(project_dir: Path, annotation_type: str) -> JsonObject | None:
    """Find the target share right chosen last on a version of the type.

    Args:
        project_dir: the project folder.
        annotation_type: the annotation type.

    Returns:
        ``{target, model}`` of the choice made last, or None when no version of the type has one.
    """
    found: JsonObject | None = None
    for number in numbers(project_dir):
        if not (version_dir(project_dir, number) / LIKELY_FILE).is_file():
            continue
        try:
            choice = version_card(project_dir, annotation_type, number).get("likely_choice")
        except ModelNotFound:
            continue
        if not isinstance(choice, dict) or not isinstance(choice.get("accuracy"), dict):
            continue
        if found is None or str(choice.get("chosen_at")) >= str(found["chosen_at"]):
            target = target_of(choice, choice.get("target"))
            found = {"target": target, "model": number, "chosen_at": str(choice.get("chosen_at"))}
    return None if found is None else {"target": found["target"], "model": found["model"]}


def exact_cut(scores: Sequence[float], level: float) -> float:
    """Give the confidence a level of the curve stands for (the curve keeps its levels rounded).

    Args:
        scores: the confidence of each measured image.
        level: a level of the curve.

    Returns:
        The lowest confidence at the level or above it.
    """
    values = np.asarray(scores, dtype=np.float64)
    return float(values[values >= level - TOLERANCE].min())


def fold_cut(points: Points, rows: np.ndarray, own: float | None, target: float) -> float | None:
    """Give the Likely level the target reaches on the images outside one part, or the own level.

    Args:
        points: the confidence, the correctness, the group and the reference class of each measured image.
        rows: the images of the part left out.
        own: the level the version calibrated on its examples.
        target: the share right wanted.

    Returns:
        The cut that part is answered with (None: nothing is Likely).
    """
    scores, right, groups, _ = points
    rest = [index for index in range(len(scores)) if not rows[index]]
    found = coverage_curve(
        [scores[i] for i in rest], [right[i] for i in rest], [groups[i] for i in rest], True, own, target
    )
    reached = found.get("target")
    if not isinstance(reached, dict) or not reached["reachable"]:
        return own
    return exact_cut([scores[i] for i in rest], float(reached["level"]["level"]))


def crossfit_likely(points: Points, own: float | None, target: float) -> JsonObject:
    """Count the Likely answers of a target with cross-fitting: each image by a level chosen without it.

    Args:
        points: the confidence, the correctness, the group and the reference class of each measured image.
        own: the level the version calibrated on its examples (used by a part where the target is out of
            reach).
        target: the share right wanted.

    Returns:
        ``{counted, folds, n, coverage, right, accuracy}``; ``accuracy`` (``{value, low, high}``) is None
        below ``LIKELY_MIN_ANSWERS`` Likely answers.
    """
    values = np.asarray(points[0], dtype=np.float64)
    values = np.where(np.isnan(values), NEVER, values)
    flags = np.asarray(points[1], dtype=bool)
    part = split(points[2], flags)
    likely = np.zeros(values.size, dtype=bool)
    for held in range(FOLDS):
        rows = part == held
        cut = fold_cut(points, rows, own, target) if rows.any() else None
        if cut is not None:
            likely[rows] = values[rows] >= cut
    count, hits = int(likely.sum()), int((likely & flags).sum())
    found = share(hits, count)
    accuracy = None if count < LIKELY_MIN_ANSWERS else {key: found[key] for key in ("value", "low", "high")}
    return {
        "counted": CROSS_FITTED,
        "folds": FOLDS,
        "n": count,
        "coverage": rounded(count / values.size) if values.size else None,
        "right": hits,
        "accuracy": accuracy,
    }


def level_for(points: Points, enough: bool, own: float | None, saved: JsonObject | None) -> JsonObject:
    """Decide the Likely level of a version: the one that reaches the target, or its own.

    Args:
        points: the confidence, the correctness, the group and the reference class of each measured image.
        enough: whether the measured images reach the floor of the measure.
        own: the level the version calibrated on its examples (None: no answer is Likely).
        saved: ``saved_target``, or None.

    Returns:
        ``{source, target, from_model, reason, level, own}``; with ``source`` ``target`` also ``n``,
        ``coverage``, ``measured`` and ``accuracy`` (the row of the curve at that level, on the images that
        chose it) and ``cross_fitted`` (``crossfit_likely``); with ``reason`` ``unreachable_apart`` also
        ``measured`` and ``cross_fitted``.
    """
    used: JsonObject = {
        "source": OWN,
        "target": None,
        "from_model": None,
        "reason": None,
        "level": own,
        "own": own,
    }
    if saved is None:
        return used
    used.update(target=saved["target"], from_model=saved["model"])
    scores, right, groups, _ = points
    found = coverage_curve(scores, right, groups, enough, own, float(saved["target"]))
    if found["status"] != MEASURED:
        used["reason"] = NOT_ENOUGH_DATA
        return used
    reached = found["target"]
    if not reached["reachable"]:
        used["reason"] = UNREACHABLE
        return used
    apart = crossfit_likely(points, own, float(saved["target"]))
    if apart["accuracy"] is None:
        used.update(reason=UNREACHABLE_APART, measured=found["n"], cross_fitted=apart)
        return used
    row = reached["level"]
    used.update(
        source=TARGET,
        level=exact_cut(scores, float(row["level"])),
        n=row["n"],
        coverage=row["coverage"],
        measured=found["n"],
        accuracy=row["accuracy"],
        cross_fitted=apart,
    )
    return used


def relevel(levels: Sequence[str], margins: np.ndarray, cut: float) -> list[str]:
    """Sort the answers of a classifier with a new Likely level.

    Args:
        levels: the level of each answer; Don't know stays Don't know.
        margins: the margin of each answer.
        cut: the margin from which an answer is Likely.

    Returns:
        The levels: Likely from the cut (on the margin a suggestion keeps), else Uncertain.
    """
    return [
        level if level == DONT_KNOW else LIKELY if round(float(margin), MARGIN_DIGITS) >= cut else UNCERTAIN
        for level, margin in zip(levels, margins, strict=True)
    ]


def answers_level(
    answers: Mapping[str, JsonObject],
    entries: Mapping[str, LabelEntry | None],
    groups: Mapping[str, str],
    examples: Sequence[str],
    own: float | None,
    saved: JsonObject | None,
    classes: Sequence[str] = (),
) -> JsonObject:
    """Decide the Likely level of a classifier from its answers on the images kept to measure.

    Args:
        answers: image id to ``{class, margin, ...}``.
        entries: image id to label index entry.
        groups: image id to near-duplicate group.
        examples: the images the version learned from.
        own: the level the version calibrated on its examples (None: no answer is Likely).
        saved: ``saved_target``, or None.
        classes: the classes of the version: one with no image kept to measure is under the floor, as in the
            measure.

    Returns:
        ``level_for``.
    """
    kept, _ = kept_apart(entries, examples, groups)
    points = classification_points(answers, measured_entries(kept), groups)
    return level_for(points, classes_enough(points[3], classes), own, saved)


def finetune_level(
    project_dir: Path,
    annotation_type: str,
    answers: dict[str, JsonObject],
    threshold: float,
    entries: Mapping[str, LabelEntry | None],
    groups: Mapping[str, str],
    examples: Sequence[str],
    classes: Sequence[str] = (),
) -> tuple[float, JsonObject]:
    """Give a fine-tuned version the Likely level of the target chosen last, or keep its own.

    The answers are sorted again in place when the target gives a level (Likely from the cut, else Uncertain).

    Args:
        project_dir: the project folder.
        annotation_type: the annotation type.
        answers: image id to answer ``{class, margin, level, ...}``.
        threshold: the margin the version calibrated on its validation images.
        entries: image id to label index entry.
        groups: image id to near-duplicate group.
        examples: the images the version learned from.
        classes: the classes the version learned.

    Returns:
        The margin from which an answer is Likely, and ``level_for``.
    """
    own = threshold if np.isfinite(threshold) else None
    saved = saved_target(project_dir, annotation_type)
    if saved is None:
        return threshold, level_for(([], [], [], []), False, own, None)
    used = answers_level(answers, entries, groups, examples, own, saved, classes)
    if used["source"] != TARGET:
        return threshold, used
    cut = float(used["level"])
    for answer in answers.values():
        if answer["level"] != DONT_KNOW:
            answer["level"] = LIKELY if round(float(answer["margin"]), MARGIN_DIGITS) >= cut else UNCERTAIN
    return cut, used


def classification_level(
    project_dir: Path,
    annotation_type: str,
    found: tuple[Model, Predictions, list[str]],
    entries: Mapping[str, LabelEntry | None],
    groups: Mapping[str, str],
    examples: Sequence[str],
) -> tuple[Model, Predictions, JsonObject]:
    """Give a new classifier the Likely level of the target chosen last, or keep its own.

    Args:
        project_dir: the project folder.
        annotation_type: the annotation type.
        found: the head, its answers and the image id of each answer.
        entries: image id to label index entry.
        groups: image id to near-duplicate group.
        examples: the images the version learned from.

    Returns:
        The head and the answers with the level used (unchanged with its own level) and ``level_for``.
    """
    model, predictions, ids = found
    own = float(model.margin_threshold) if np.isfinite(model.margin_threshold) else None
    saved = saved_target(project_dir, annotation_type)
    if saved is None:
        return model, predictions, level_for(([], [], [], []), False, own, None)
    answers = {
        image_id: {
            "class": predictions.classes[int(predictions.top[row])],
            "level": predictions.level[row],
            "margin": round(float(predictions.margin[row]), MARGIN_DIGITS),
        }
        for row, image_id in enumerate(ids)
    }
    used = answers_level(answers, entries, groups, examples, own, saved, list(model.classes))
    if used["source"] != TARGET:
        return model, predictions, used
    cut = float(used["level"])
    levels = relevel(predictions.level, predictions.margin, cut)
    return replace(model, margin_threshold=cut), replace(predictions, level=levels), used


def anomaly_level(
    project_dir: Path,
    annotation_type: str,
    levels: Levels,
    kept: tuple[Mapping[str, float], Mapping[str, str]],
    parts: Mapping[str, str],
    normal: str,
) -> tuple[Levels, JsonObject]:
    """Give a new anomaly version the Likely abnormal level of the target chosen last, or keep its own.

    Args:
        project_dir: the project folder.
        annotation_type: the annotation type.
        levels: the levels the version calibrated.
        kept: the score of each measured image and its reference class.
        parts: image id to physical part (resampled whole).
        normal: the id of the reserved Normal class.

    Returns:
        The levels with the Likely abnormal level used, and ``level_for``.
    """
    own = levels.likely_abnormal if np.isfinite(levels.likely_abnormal) else None
    saved = saved_target(project_dir, annotation_type)
    if saved is None:
        return levels, level_for(([], [], [], []), False, own, None)
    scores, reference = kept
    points = anomaly_points(scores, reference, parts, normal, levels.threshold.value)
    used = level_for(points, sides_enough(points[1]), own, saved)
    if used["source"] != TARGET:
        return levels, used
    return replace(levels, likely_abnormal=float(used["level"])), used
