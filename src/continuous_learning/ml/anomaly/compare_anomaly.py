"""Compare two versions of the anomaly type on the images kept to measure: is B better than A? (NumPy only).

Every learning of the anomaly type keeps the image score of each image kept to measure it scored
(``models/m<N>/reference_scores.json``, written by ``ml/anomaly/learn.py``; never shown, never a
suggestion). The comparison takes the images that are still kept to measure **and** that both versions
scored, so the two are judged on exactly the same images; an image in the near-duplicate group of an example
of either version is left out of both (``similar_to_example``). The primary metric of the type is the image
AUROC (Normal against every defect class, ``ml/anomaly/anomaly.py``).

**Verdict.** A **paired** group bootstrap, as ``ml/measure/compare.py``: the physical parts (the import
folder joined with the near-duplicates, as the leave-one-out scores of the version) are resampled with
replacement (the same draw for both versions, seeded), the AUROC of each version is computed on every
resample, and the 95% interval of the difference B - A decides (``better``, ``worse``,
``no_clear_difference``); ``not_enough_data`` when a side (Normal, defect) has fewer than ``FLOOR_PER_SIDE``
common images. There is no McNemar confirmation: a score is not right or wrong on its own, only its rank
against the other side counts.

The answer has the shape of ``ml/measure/compare.py`` (``primary`` is ``auroc``), with ``sides``: the images
and groups of each side.
"""

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from continuous_learning.core.errors_ml import ModelsNotComparable
from continuous_learning.core.errors_projects import DamagedFile
from continuous_learning.core.storage import JsonObject, read_json, write_json
from continuous_learning.labeling.classes.label_index import LabelEntry
from continuous_learning.ml.anomaly.anomaly import ABNORMAL, FLOOR_PER_SIDE, NORMAL, auroc
from continuous_learning.ml.core.groups import kept_apart
from continuous_learning.ml.measure.compare import NOT_ENOUGH_DATA, examples_of, verdict_of
from continuous_learning.ml.measure.measure import RESAMPLES, SEED, estimate, interval
from continuous_learning.ml.versions.models import version_card, version_dir

FORMAT_VERSION = 1
REFERENCE_SCORES_FILE = "reference_scores.json"
PRIMARY = "auroc"


def write_reference_scores(project_dir: Path, number: int, scores: Mapping[str, float]) -> None:
    """Keep the image score of every image kept to measure a version scored.

    Args:
        project_dir: the project folder.
        number: the version (its folder exists).
        scores: image id to its image score.
    """
    write_json(
        version_dir(project_dir, number) / REFERENCE_SCORES_FILE,
        {"format_version": FORMAT_VERSION, "scores": {key: float(value) for key, value in scores.items()}},
    )


def read_reference_scores(project_dir: Path, number: int) -> dict[str, float] | None:
    """Read the scores a version kept of the images kept to measure.

    Args:
        project_dir: the project folder.
        number: the version.

    Returns:
        Image id to score, or None for a version that kept none (made before they were kept, or not anomaly).

    Raises:
        DamagedFile: if the file cannot be read.
    """
    path = version_dir(project_dir, number) / REFERENCE_SCORES_FILE
    if not path.is_file():
        return None
    scores = read_json(path, FORMAT_VERSION).get("scores")
    if not isinstance(scores, dict) or not all(isinstance(value, int | float) for value in scores.values()):
        raise DamagedFile(path)
    return {str(key): float(value) for key, value in scores.items()}


def group_rows(groups: Sequence[str]) -> list[np.ndarray]:
    """Give the rows of each physical part.

    Args:
        groups: the group of each image.

    Returns:
        One array of rows per group, groups in sorted order.
    """
    names, members = np.unique(np.asarray(groups), return_inverse=True)
    return [np.flatnonzero(members == index) for index in range(len(names))]


def paired_auroc_difference(
    first: Sequence[float],
    second: Sequence[float],
    abnormal: Sequence[bool],
    groups: Sequence[str],
    resamples: int = RESAMPLES,
    seed: int = SEED,
) -> tuple[float, float, float]:
    """Give the image AUROC of ``second`` minus that of ``first`` with a paired group-bootstrap interval.

    Args:
        first: the image scores of version A.
        second: the image scores of version B, on the same images.
        abnormal: whether each image is a defect image.
        groups: the physical part of each image.
        resamples: bootstrap resamples.
        seed: the seed of the resampling.

    Returns:
        The difference on the images themselves and the bounds of its 95% interval (a resample with an empty
        side is ignored).
    """
    values_a = np.asarray(first, dtype=np.float64)
    values_b = np.asarray(second, dtype=np.float64)
    flags = np.asarray(abnormal, dtype=bool)
    rows = group_rows(groups)
    generator = np.random.default_rng(seed)
    samples = np.full(resamples, np.nan)
    for draw in range(resamples):
        picked = np.concatenate([rows[index] for index in generator.integers(0, len(rows), len(rows))])
        side = flags[picked]
        samples[draw] = auroc(values_b[picked][~side], values_b[picked][side]) - auroc(
            values_a[picked][~side], values_a[picked][side]
        )
    low, high = interval(samples)
    point = auroc(values_b[~flags], values_b[flags]) - auroc(values_a[~flags], values_a[flags])
    return float(point), float(low), float(high)


def side_of(card: JsonObject, scores: Sequence[float], abnormal: Sequence[bool]) -> JsonObject:
    """Describe one version of a comparison.

    Args:
        card: the card of the version.
        scores: its image scores on the common images.
        abnormal: whether each one is a defect image.

    Returns:
        ``{model, family, variant, auroc}`` (``auroc`` is None with an empty side).
    """
    values = np.asarray(scores, dtype=np.float64)
    flags = np.asarray(abnormal, dtype=bool)
    value = auroc(values[~flags], values[flags])
    return {
        "model": card["number"],
        "family": card.get("family"),
        "variant": card.get("variant"),
        "auroc": None if np.isnan(value) else round(value, 4),
    }


def sides_of(abnormal: Sequence[bool], groups: Sequence[str]) -> list[JsonObject]:
    """Count the images and the physical parts of each side.

    Args:
        abnormal: whether each image is a defect image.
        groups: the group of each image.

    Returns:
        ``[{side, n, groups}]`` for ``normal`` then ``abnormal``.
    """
    found: list[JsonObject] = []
    for side in (NORMAL, ABNORMAL):
        members = [group for group, flag in zip(groups, abnormal, strict=True) if flag == (side == ABNORMAL)]
        found.append({"side": side, "n": len(members), "groups": len(set(members))})
    return found


def compare_anomaly(
    project_dir: Path,
    annotation_type: str,
    a: int,
    b: int,
    entries: Mapping[str, LabelEntry | None],
    groups: Mapping[str, str],
    normal: str,
    near: Mapping[str, str],
) -> JsonObject:
    """Compare two versions of the anomaly type on the images kept to measure both scored.

    Args:
        project_dir: the project folder.
        annotation_type: the annotation type.
        a: the version compared against.
        b: the version judged.
        entries: image id to label index entry.
        groups: image id to its physical part (``anomaly/learn.part_groups``).
        normal: the id of the reserved Normal class.
        near: image id to near-duplicate group: an image kept to measure in the group of an example of
            either version is left out of both (``groups.kept_apart``).

    Returns:
        ``{a, b, primary, verdict, blocked, n, groups, similar_to_example, floor, sides, classes, resamples,
        seed}``; ``similar_to_example`` counts the images left out as nearly the same as an example;
        ``sides`` is ``[{side, n, groups}]`` for ``normal`` and ``abnormal``, ``classes`` the images per
        reference class; ``difference`` (``{value, low, high}`` of the AUROC of B minus A) is there unless the
        verdict is ``not_enough_data``.

    Raises:
        ModelNotFound: if a version does not exist.
        ModelsNotComparable: if a version kept no scores or no image kept to measure was scored by both.
    """
    card_a = version_card(project_dir, annotation_type, a)
    card_b = version_card(project_dir, annotation_type, b)
    scores_a, scores_b = read_reference_scores(project_dir, a), read_reference_scores(project_dir, b)
    if scores_a is None or scores_b is None:
        raise ModelsNotComparable(a, b, "answers_not_kept")
    truth: list[str] = []
    first: list[float] = []
    second: list[float] = []
    group_ids: list[str] = []
    kept, left_out = kept_apart(entries, examples_of(project_dir, (a, b)), near)
    for image_id, entry in sorted(kept.items()):
        if entry is None or not entry.in_evaluation or entry.reference is None:
            continue
        if image_id in scores_a and image_id in scores_b:
            truth.append(entry.reference)
            first.append(scores_a[image_id])
            second.append(scores_b[image_id])
            group_ids.append(groups.get(image_id, image_id))
    if not truth:
        raise ModelsNotComparable(a, b, "no_common_reference")
    abnormal = [name != normal for name in truth]
    sides = sides_of(abnormal, group_ids)
    result: JsonObject = {
        "a": side_of(card_a, first, abnormal),
        "b": side_of(card_b, second, abnormal),
        "primary": PRIMARY,
        "n": len(truth),
        "groups": len(set(group_ids)),
        "similar_to_example": left_out,
        "floor": FLOOR_PER_SIDE,
        "blocked": False,
        "sides": sides,
        "classes": [{"class": name, "n": truth.count(name)} for name in sorted(set(truth))],
        "resamples": RESAMPLES,
        "seed": SEED,
    }
    if any(int(side["n"]) < FLOOR_PER_SIDE for side in sides):
        return {**result, "verdict": NOT_ENOUGH_DATA}
    value, low, high = paired_auroc_difference(first, second, abnormal, group_ids)
    return {**result, "verdict": verdict_of(low, high), "difference": estimate(value, low, high)}
