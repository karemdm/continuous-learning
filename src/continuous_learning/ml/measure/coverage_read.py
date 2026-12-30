"""Read what a version kept and draw the coverage of its Likely level (``coverage.py``), no model run.

- **classification**: the margin of each answer kept in ``answers.json`` on the images kept to measure; an
  answer of "Don't know" is never Likely, at any level. The level now is ``head.margin_threshold``.
  The floor is the one of the measure: ``FLOOR_PER_CLASS`` images kept to measure in every class.
- **anomaly**: the image score kept in ``reference_scores.json``; Likely abnormal is a score above the
  threshold of the version, from a cut up (the images on the normal side are never Likely abnormal), and an
  answer is right when the image is a defect image. The level now is ``levels.likely_abnormal`` of the card.
  The floor is the one of the measure: ``FLOOR_PER_SIDE`` images on each side.

Only the images kept to measure count, as in Measure: an image nearly the same as an example of the version is
left out (``similar_to_example``). The answer says on how many images it was drawn (``n``).
"""

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from continuous_learning.core.errors_ml import CoverageNotAvailable
from continuous_learning.core.storage import JsonObject
from continuous_learning.data.groups import kept_apart
from continuous_learning.labeling.classes.label_index import LabelEntry
from continuous_learning.labeling.classes.review import DONT_KNOW
from continuous_learning.ml.anomaly.anomaly import FLOOR_PER_SIDE
from continuous_learning.ml.anomaly.compare_anomaly import read_reference_scores
from continuous_learning.ml.measure.compare import examples_of
from continuous_learning.ml.measure.coverage import NEVER, coverage_curve
from continuous_learning.ml.measure.measure import FLOOR_PER_CLASS, RESAMPLES, SEED
from continuous_learning.ml.versions.models import version_card
from continuous_learning.ml.versions.versions import read_answers
from continuous_learning.projects.project_models import ANOMALY, CLASSIFICATION


def measured_entries(entries: Mapping[str, LabelEntry | None]) -> dict[str, str]:
    """List the images kept to measure with their reference class.

    Args:
        entries: image id to label index entry.

    Returns:
        Image id to reference class, sorted by id.
    """
    return {
        image_id: entry.reference
        for image_id, entry in sorted(entries.items())
        if entry is not None and entry.in_evaluation and entry.reference is not None
    }


def finite_or_none(value: object) -> float | None:
    """Read a cut point of a card.

    Args:
        value: the stored value (None when no answer is Likely).

    Returns:
        The number, or None.
    """
    return float(value) if isinstance(value, int | float) else None


def classification_points(
    answers: Mapping[str, Mapping[str, object]], reference: Mapping[str, str], groups: Mapping[str, str]
) -> tuple[list[float], list[bool], list[str], list[str]]:
    """Take the confidence and the correctness of the answers of a classifier for the measured images.

    Args:
        answers: image id to answer (``class``, ``level`` and ``margin``, as a suggestion keeps them).
        reference: image id to reference class.
        groups: image id to near-duplicate group.

    Returns:
        The margins (``NEVER`` for Don't know), whether each answer is right, the groups and the reference
        classes, for the images that have an answer.
    """
    scores: list[float] = []
    right: list[bool] = []
    group_ids: list[str] = []
    truth: list[str] = []
    for image_id, name in reference.items():
        answer = answers.get(image_id)
        if answer is None:
            continue
        margin = answer.get("margin")
        never = answer.get("level") == DONT_KNOW or not isinstance(margin, int | float)
        scores.append(NEVER if never else float(margin))  # type: ignore[arg-type]
        right.append(str(answer["class"]) == name)
        group_ids.append(groups.get(image_id, image_id))
        truth.append(name)
    return scores, right, group_ids, truth


def classification_inputs(
    project_dir: Path, number: int, reference: Mapping[str, str], groups: Mapping[str, str]
) -> tuple[list[float], list[bool], list[str], list[str]]:
    """Take the confidence and the correctness of what a classifier kept for the measured images.

    Args:
        project_dir: the project folder.
        number: the version.
        reference: image id to reference class.
        groups: image id to near-duplicate group.

    Returns:
        ``classification_points`` of the answers the version kept.

    Raises:
        CoverageNotAvailable: ``answers_not_kept`` if the version kept no answers.
    """
    answers = read_answers(project_dir, number)
    if answers is None:
        raise CoverageNotAvailable(number, "answers_not_kept")
    return classification_points(answers, reference, groups)


def classes_enough(truth: Sequence[str], classes: Sequence[str] = ()) -> bool:
    """Say whether the measured images of a classifier reach the floor of ``measure.measure``.

    Args:
        truth: the reference class of each measured image.
        classes: the classes of the model: one with no reference image is under the floor, so the curve waits
            as the measure withholds its headline.

    Returns:
        Whether every class of the reference and of the model has ``FLOOR_PER_CLASS`` images.
    """
    return all(truth.count(name) >= FLOOR_PER_CLASS for name in set(truth) | set(classes))


def sides_enough(right: Sequence[bool]) -> bool:
    """Say whether the measured images of the anomaly type reach the floor of the measure.

    Args:
        right: whether each measured image is a defect image.

    Returns:
        Whether each side, Normal and defect, has ``FLOOR_PER_SIDE`` images.
    """
    defect = sum(right)
    return min(defect, len(right) - defect) >= FLOOR_PER_SIDE


def anomaly_points(
    kept: Mapping[str, float],
    reference: Mapping[str, str],
    parts: Mapping[str, str],
    normal: str,
    threshold: float | None,
) -> tuple[list[float], list[bool], list[str], list[str]]:
    """Take the image score and the correctness of a "defect" answer for the measured images.

    Args:
        kept: image id to image score.
        reference: image id to reference class.
        parts: image id to physical part (resampled whole).
        normal: the id of the reserved Normal class.
        threshold: the score above which an answer is abnormal (None: no threshold, nothing is abnormal).

    Returns:
        The scores (``NEVER`` on the normal side), whether each image is a defect image, the parts and the
        reference classes, for the images that have a score.
    """
    scores: list[float] = []
    right: list[bool] = []
    group_ids: list[str] = []
    truth: list[str] = []
    for image_id, name in reference.items():
        if image_id not in kept:
            continue
        above = threshold is not None and kept[image_id] > threshold
        scores.append(kept[image_id] if above else NEVER)
        right.append(name != normal)
        group_ids.append(parts.get(image_id, image_id))
        truth.append(name)
    return scores, right, group_ids, truth


def anomaly_inputs(
    project_dir: Path,
    number: int,
    reference: Mapping[str, str],
    parts: Mapping[str, str],
    normal: str,
    threshold: float | None,
) -> tuple[list[float], list[bool], list[str], list[str]]:
    """Take the image score and the correctness of a "defect" answer from the scores a version kept.

    Args:
        project_dir: the project folder.
        number: the version.
        reference: image id to reference class.
        parts: image id to physical part (resampled whole).
        normal: the id of the reserved Normal class.
        threshold: the score above which an answer is abnormal (None: no threshold, nothing is abnormal).

    Returns:
        ``anomaly_points`` of the scores the version kept.

    Raises:
        CoverageNotAvailable: ``answers_not_kept`` if the version kept no scores.
    """
    kept = read_reference_scores(project_dir, number)
    if kept is None:
        raise CoverageNotAvailable(number, "answers_not_kept")
    return anomaly_points(kept, reference, parts, normal, threshold)


def version_coverage(
    project_dir: Path,
    annotation_type: str,
    number: int,
    entries: Mapping[str, LabelEntry | None],
    groups: Mapping[str, str],
    parts: Mapping[str, str] | None = None,
    normal: str = "",
    target: float | None = None,
    resamples: int = RESAMPLES,
    seed: int = SEED,
    apart: Callable[[tuple[list[float], list[bool], list[str], list[str]], float | None, float], JsonObject]
    | None = None,
) -> JsonObject:
    """Draw the coverage of the Likely level of a version from what it kept.

    Args:
        project_dir: the project folder.
        annotation_type: ``classification`` or ``anomaly``.
        number: the version.
        entries: image id to label index entry.
        groups: image id to near-duplicate group.
        parts: anomaly only: image id to physical part (``anomaly/parts.part_groups``).
        normal: anomaly only: the id of the reserved Normal class.
        target: the share of right answers wanted, in (0, 1], or None.
        resamples: bootstrap resamples.
        seed: the seed.
        apart: counts the Likely answers of a target with cross-fitting (``likely_target.crossfit_likely``);
            without it the target is read on the images that chose the level only.

    Returns:
        ``coverage.coverage_curve`` with ``model``, ``type``, ``floor`` and ``similar_to_example``.

    Raises:
        ModelNotFound: if the version does not exist.
        CoverageNotAvailable: ``type`` for a type without a Likely level, ``answers_not_kept`` for a version
            that kept nothing to draw from.
    """
    card = version_card(project_dir, annotation_type, number)
    if annotation_type not in (CLASSIFICATION, ANOMALY):
        raise CoverageNotAvailable(number, "type")
    kept, left_out = kept_apart(entries, examples_of(project_dir, (number,)), groups)
    reference = measured_entries(kept)
    if annotation_type == CLASSIFICATION:
        head = card.get("head")
        current = finite_or_none(head.get("margin_threshold") if isinstance(head, dict) else None)
        scores, right, group_ids, truth = classification_inputs(project_dir, number, reference, groups)
        floor = FLOOR_PER_CLASS
        model_classes = card.get("classes")
        names = [str(name) for name in model_classes] if isinstance(model_classes, list) else []
        enough = classes_enough(truth, names)
    else:
        levels = card.get("levels")
        levels = levels if isinstance(levels, dict) else {}
        current = finite_or_none(levels.get("likely_abnormal"))
        scores, right, group_ids, truth = anomaly_inputs(
            project_dir, number, reference, parts or {}, normal, finite_or_none(levels.get("threshold"))
        )
        floor = FLOOR_PER_SIDE
        enough = sides_enough(right)
    found = coverage_curve(scores, right, group_ids, enough, current, target, resamples, seed)
    asked = found.get("target")
    if apart is not None and target is not None and isinstance(asked, dict) and asked["reachable"]:
        counted = apart((list(scores), list(right), list(group_ids), list(truth)), current, target)
        asked["apart"] = counted
        if counted["accuracy"] is None:  # reached only on the images that chose it: not used
            asked["reachable"] = False
            asked["reason"] = "unreachable_apart"
    return {**found, "model": number, "type": annotation_type, "floor": floor, "similar_to_example": left_out}
