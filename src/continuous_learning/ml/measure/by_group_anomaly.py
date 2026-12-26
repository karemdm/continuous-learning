"""Measure a version of the anomaly type by group of images: a tag or an import batch (NumPy only).

Every learning of the anomaly type keeps the image score of each image kept to measure it scored
(``ml/anomaly/compare_anomaly.py``). A group is measured by the metric of the whole measure: the image AUROC
(Normal against every defect class) with its group-bootstrap interval over the physical parts and its floor
(``FLOOR_PER_SIDE`` images on each side), by ``ml/anomaly/anomaly.measure_auroc``. A group of defect images
only (a tag of one defect type) has no Normal side of its own, so it is ranked against every Normal image kept
to measure: the AUROC of that defect type, resampled by physical part like the whole measure. A group of
Normal images only has nothing to rank and says so. An image of a group is
wrong when the version is wrong at its threshold: a defect image at or below it, or a Normal image above it.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from continuous_learning.core.errors_ml import GroupsNotAvailable
from continuous_learning.core.storage import JsonObject
from continuous_learning.labeling.classes.label_index import LabelEntry
from continuous_learning.ml.anomaly.anomaly import measure_auroc
from continuous_learning.ml.anomaly.compare_anomaly import read_reference_scores
from continuous_learning.ml.measure.by_group import Measured
from continuous_learning.ml.measure.measure import MEASURED, RESAMPLES, SEED


@dataclass(frozen=True)
class Scored:
    """An image kept to measure with the score a version of the anomaly type gave it.

    Attributes:
        image_id: the image.
        score: its image score.
        abnormal: whether its reference is a defect class.
        part: its physical part (``ml/anomaly/parts.part_groups``).
    """

    image_id: str
    score: float
    abnormal: bool
    part: str


def scored_images(
    project_dir: Path,
    number: int,
    kept: Mapping[str, LabelEntry | None],
    normal: str,
    parts: Mapping[str, str],
) -> list[Scored]:
    """List the images kept to measure a version of the anomaly type scored.

    Args:
        project_dir: the project folder.
        number: the version.
        kept: image id to label index entry (images near an example already left out).
        normal: the id of the reserved Normal class.
        parts: image id to its physical part.

    Returns:
        The images with their score and side, by id.

    Raises:
        GroupsNotAvailable: ``answers_not_kept`` if the version kept no scores.
    """
    scores = read_reference_scores(project_dir, number)
    if scores is None:
        raise GroupsNotAvailable(number, "answers_not_kept")
    return [
        Scored(image_id, scores[image_id], entry.reference != normal, parts.get(image_id, image_id))
        for image_id, entry in sorted(kept.items())
        if entry is not None and entry.in_evaluation and entry.reference is not None and image_id in scores
    ]


def defects_only(images: Sequence[Scored], chosen: Sequence[int]) -> bool:
    """Tell whether a group holds defect images only.

    Args:
        images: the measured images.
        chosen: the positions of the images of the group.

    Returns:
        True when the group has images and every one of them is a defect image.
    """
    return bool(chosen) and all(images[position].abnormal for position in chosen)


def ranked(images: Sequence[Scored], chosen: Sequence[int]) -> list[int]:
    """Give the positions a group is ranked on: its own, and every Normal image for a group of defects only.

    Args:
        images: the measured images.
        chosen: the positions of the images of the group.

    Returns:
        The positions of the group, then those of the Normal images outside it when the group holds defect
        images only.
    """
    if not defects_only(images, chosen):
        return list(chosen)
    inside = set(chosen)
    return [
        *chosen,
        *(position for position, image in enumerate(images) if not image.abnormal and position not in inside),
    ]


def anomaly_measured(
    images: Sequence[Scored], chosen: Sequence[int], resamples: int = RESAMPLES, seed: int = SEED
) -> Measured:
    """Measure the scores of a version of the anomaly type on some images, as the whole measure does.

    Args:
        images: the measured images.
        chosen: the positions of the images of the group.
        resamples: bootstrap resamples.
        seed: the seed of the resampling.

    Returns:
        The image AUROC with its interval; ``not_enough_data`` when a side has fewer than ``FLOOR_PER_SIDE``
        (``one_side`` when the group holds Normal images only). A group of defect images only is ranked
        against every Normal image of ``images`` (``vs_normal``); its ``n`` counts its own images.
    """
    own = len(chosen)
    vs_normal = defects_only(images, chosen)
    picked = [images[position] for position in ranked(images, chosen)]
    found = measure_auroc(
        [image.score for image in picked],
        [image.abnormal for image in picked],
        [image.part for image in picked],
        resamples,
        seed,
    )
    status = str(found["status"])
    value = found.get("auroc") if status == MEASURED else None
    one_side = status != MEASURED and bool(picked) and not any(image.abnormal for image in picked)
    return Measured(own, own, status, value, one_side=one_side, vs_normal=vs_normal)


def anomaly_threshold(card: JsonObject) -> float | None:
    """Give the threshold a version of the anomaly type was saved with.

    Args:
        card: the card of the version.

    Returns:
        The threshold of its levels, or None when it has none (too few Normal images).
    """
    value = card.get("levels", {}).get("threshold")
    return None if value is None else float(value)


def anomaly_wrong(images: Sequence[Scored], threshold: float | None, chosen: Sequence[int]) -> list[str]:
    """Give the images of a group a version of the anomaly type got wrong at its threshold.

    Args:
        images: the measured images.
        threshold: the threshold of the version (None: no image is wrong, there is no answer to judge).
        chosen: the positions of the images of the group.

    Returns:
        The ids, sorted, of the defect images at or below the threshold and the Normal images above it.
    """
    if threshold is None:
        return []
    return sorted(images[p].image_id for p in chosen if images[p].abnormal != (images[p].score > threshold))
