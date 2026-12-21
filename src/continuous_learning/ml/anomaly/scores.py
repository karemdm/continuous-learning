"""The scores of a bank: what the worker writes, the suggestions built from them and their measure."""

import json
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from continuous_learning.core.storage import JsonObject
from continuous_learning.labeling.classes.label_index import LabelEntry
from continuous_learning.ml.anomaly.anomaly import (
    ABNORMAL,
    Levels,
    level_of,
    map_values,
    measure_auroc,
)
from continuous_learning.ml.anomaly.order import anomaly_order
from continuous_learning.ml.embeddings.heads import UNCERTAIN, wilson_lower
from continuous_learning.ml.embeddings.ranking import pool_of
from continuous_learning.ml.measure.measure import MEASURED
from continuous_learning.ml.workers._common import BANK_FILE

# The most useful order is kept only when it saves labels against random order; the replay of
# tools/eval/anomaly/order.py did not, so the version keeps none (docs/models/anomaly.md)
WRITES_ORDER = False


MAPS_FOLDER = "maps"  # in the version folder: the map of every image it suggested for or labelled a defect


OUT = "out"


SHARE_Z = (
    1.959964  # the Wilson interval of the shares at the threshold: 95%, the confidence of ``measure.py``
)


def share(hits: int, total: int) -> JsonObject:
    """Give a share with its 95% Wilson interval.

    Args:
        hits: how many count.
        total: out of how many.

    Returns:
        ``{hits, n, value, low, high}``; the three numbers null when ``total`` is 0.
    """
    if total <= 0:
        return {"hits": hits, "n": total, "value": None, "low": None, "high": None}
    low = float(wilson_lower(np.asarray(hits, np.float64), np.asarray(total, np.float64), SHARE_Z))
    high = 1.0 - float(
        wilson_lower(np.asarray(total - hits, np.float64), np.asarray(total, np.float64), SHARE_Z)
    )
    return {
        "hits": hits,
        "n": total,
        "value": round(hits / total, 4),
        "low": round(max(0.0, low), 4),  # 0 hits: the bound is 0, never a rounding just below it (-0.0)
        "high": round(min(1.0, high), 4),
    }


def measure_anomaly(
    scores: Sequence[float], abnormal: Sequence[bool], groups: Sequence[str], threshold: float | None
) -> JsonObject:
    """Measure a version on the images kept to measure: image AUROC and the shares at the threshold.

    Args:
        scores: the image score of each image kept to measure.
        abnormal: whether its reference is a defect class.
        groups: its physical part (the import folder joined with its near-duplicates, or the near-duplicates).
        threshold: the threshold of the version (None: no shares).

    Returns:
        ``measure_auroc`` (``ml/anomaly/anomaly.py``) with, when measured and with a threshold,
        ``at_threshold``: ``defects_found`` (defect images above it) and ``normal_flagged`` (Normal images
        above it), each a ``share``.
    """
    result = measure_auroc(scores, abnormal, groups)
    if result["status"] != MEASURED or threshold is None:
        return result
    values = np.asarray(scores, dtype=np.float64)
    flags = np.asarray(abnormal, dtype=bool)
    above = values > threshold
    result["at_threshold"] = {
        "defects_found": share(int((above & flags).sum()), int(flags.sum())),
        "normal_flagged": share(int((above & ~flags).sum()), int((~flags).sum())),
    }
    return result


def nearest_defects(
    vectors: Mapping[str, np.ndarray], asked: Sequence[str], defects: Mapping[str, str]
) -> dict[str, str]:
    """Find, for each image, the class of the nearest labelled defect image on the global DINOv2 embedding.

    Uses the global embeddings the worker wrote with the scores (``read_vectors``); an image or a defect image
    without one is left out.

    Args:
        vectors: image id to its L2-normalised global embedding.
        asked: the images.
        defects: the labelled defect images and their class.

    Returns:
        Image id to the class of its nearest defect image (only the images that have one).
    """
    defect_ids = [image_id for image_id in defects if image_id in vectors]
    ids = [image_id for image_id in asked if image_id in vectors]
    if not defect_ids or not ids:
        return {}
    nearest = np.argmax(stack(vectors, ids) @ stack(vectors, defect_ids).T, axis=1)
    return {image_id: defects[defect_ids[int(row)]] for image_id, row in zip(ids, nearest, strict=True)}


def stack(vectors: Mapping[str, np.ndarray], ids: Sequence[str]) -> np.ndarray:
    """Stack the global embeddings of some images.

    Args:
        vectors: image id to its global embedding.
        ids: the images (each one has an embedding).

    Returns:
        float32 ``(len(ids), dim)``; ``(0, 0)`` without an image.
    """
    if not ids:
        return np.zeros((0, 0), dtype=np.float32)
    return np.stack([np.asarray(vectors[image_id], dtype=np.float32) for image_id in ids])


def defect_class_of(
    image_id: str, defect_classes: Sequence[str], nearest: Mapping[str, str]
) -> tuple[str, bool]:
    """Choose the defect class of an abnormal suggestion.

    Args:
        image_id: the image.
        defect_classes: the defect classes of the type, in order.
        nearest: the class of the nearest labelled defect image of each image (``nearest_defects``).

    Returns:
        The class and whether its level may stay Likely: with one defect class, that class; with several, the
        class of the nearest labelled defect image, else the first, and never Likely (the class is a guess the
        anomaly levels do not cover).
    """
    if len(defect_classes) == 1:
        return defect_classes[0], True
    return nearest.get(image_id, defect_classes[0]), False


def guess_of(
    score: float,
    levels: Levels,
    normal: str,
    defect: tuple[str, bool],
    number: int,
    run: str,
) -> JsonObject:
    """Write the suggestion of one image: its class, its level and the other side (what a rejection gives).

    Args:
        score: the image score.
        levels: the levels of the version.
        normal: the id of the Normal class.
        defect: the defect class of the image and whether it may be Likely (``defect_class_of``).
        number: the version.
        run: the job.

    Returns:
        ``class``, ``level``, ``score`` (on the scale of the map, 0 to 1, never shown), ``top`` (the class and
        the other side), ``near`` (empty), ``model`` and ``run``.
    """
    side, level = level_of(score, levels)
    scaled = round(float(map_values(np.asarray(score), levels.threshold)), 4)
    defect_class, may_be_likely = defect
    if side == ABNORMAL:
        chosen, other = defect_class, normal
        level = level if may_be_likely else UNCERTAIN
        first, second = scaled, round(1.0 - scaled, 4)
    else:
        chosen, other = normal, defect_class
        first, second = round(1.0 - scaled, 4), scaled
    return {
        "class": chosen,
        "level": level,
        "score": first,
        "margin": round(first - second, 4),
        "top": [{"class": chosen, "score": first}, {"class": other, "score": second}],
        "near": [],
        "model": number,
        "run": run,
    }


def kept_to_measure(entry: LabelEntry | None) -> bool:
    """Tell whether an image is kept to measure.

    Args:
        entry: its label index entry.

    Returns:
        True when it is in the evaluation.
    """
    return entry is not None and entry.in_evaluation


def read_scores(folder: Path, scores_file: str, ids_file: str) -> dict[str, float]:
    """Read the scores a worker wrote, with the ids they belong to.

    Args:
        folder: the output folder.
        scores_file: the ``.npy`` of the scores.
        ids_file: the JSON list of the ids.

    Returns:
        Image id to score (empty when the files are missing).
    """
    if not (folder / scores_file).is_file() or not (folder / ids_file).is_file():
        return {}
    values = np.load(folder / scores_file)
    ids = json.loads((folder / ids_file).read_text(encoding="utf-8"))
    if not isinstance(ids, list):
        return {}
    return {str(image_id): float(value) for image_id, value in zip(ids, values, strict=False)}


def read_vectors(folder: Path, vectors_file: str, ids: Sequence[str]) -> dict[str, np.ndarray]:
    """Read the global embeddings a worker wrote, with the ids they belong to.

    Args:
        folder: the output folder.
        vectors_file: the ``.npy`` of the embeddings, one row per id.
        ids: the ids, in the order of the rows.

    Returns:
        Image id to its float32 L2-normalised embedding (empty when the file is missing or does not match).
    """
    path = folder / vectors_file
    if not path.is_file():
        return {}
    rows = np.load(path).astype(np.float32)
    if rows.ndim != 2 or len(rows) != len(ids):
        return {}
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    rows = rows / np.where(norms > 0, norms, 1.0)
    return {str(image_id): row for image_id, row in zip(ids, rows, strict=True)}


def bank_ids(folder: Path) -> list[str]:
    """Read the ids of the Normal images a ``fit`` kept in its bank.

    Args:
        folder: the output folder.

    Returns:
        The ids, in the order of the bank (empty without a bank).
    """
    path = folder / BANK_FILE
    if not path.is_file():
        return []
    with np.load(path, allow_pickle=False) as stored:
        return [str(image_id) for image_id in stored["ids"]] if "ids" in stored.files else []


def order_of(
    candidates: Sequence[str],
    scores: Mapping[str, float],
    guesses: Mapping[str, JsonObject],
    levels: Levels,
    vectors: Mapping[str, np.ndarray],
    labelled: tuple[Sequence[str], Sequence[str]],
    near: Mapping[str, str],
    number: int,
) -> list[tuple[str, str | None]]:
    """Give the most useful order of the images a version scored (``ml/anomaly/order.py``).

    Args:
        candidates: the images nobody labelled that are not kept to measure (the caller left those out).
        scores: their image scores.
        guesses: the suggestion of each one (none without a threshold).
        levels: the levels of the version (its threshold).
        vectors: image id to its global embedding.
        labelled: the images labelled Normal and the images labelled with a defect class.
        near: the near-duplicate group of each image.
        number: the version (the round of the order, ``ranking.pool_of``).

    Returns:
        ``(image id, reason)``, most useful first; an image without an embedding is left out (it follows in
        import order).
    """
    ids = [image_id for image_id in candidates if image_id in vectors and image_id in scores]
    if not ids:
        return []
    normal_ids = [image_id for image_id in labelled[0] if image_id in vectors]
    support_ids = normal_ids + [image_id for image_id in labelled[1] if image_id in vectors]
    data = stack(vectors, ids)
    return anomaly_order(
        ids,
        data,
        np.asarray([scores[image_id] for image_id in ids]),
        [str(guesses[image_id]["level"]) if image_id in guesses else UNCERTAIN for image_id in ids],
        levels.threshold,
        stack(vectors, normal_ids).reshape(-1, data.shape[1]),
        stack(vectors, support_ids).reshape(-1, data.shape[1]),
        [near.get(image_id, image_id) for image_id in ids],
        pool=pool_of(number),
    )


def kept_ids(
    entries: Mapping[str, LabelEntry | None], todo: Sequence[str], scores: Mapping[str, float]
) -> list[str]:
    """List the images kept to measure that the worker scored.

    Args:
        entries: the label index entry of every image.
        todo: the images nobody labelled.
        scores: the image scores of the version.

    Returns:
        Their ids, in the order of ``todo``.
    """
    return [image_id for image_id in todo if kept_to_measure(entries.get(image_id)) and image_id in scores]


def measure_kept(
    entries: Mapping[str, LabelEntry | None],
    ids: Sequence[str],
    scores: Mapping[str, float],
    normal: str,
    groups: Mapping[str, str],
    threshold: float | None,
) -> JsonObject:
    """Measure a version on the images kept to measure (``measure_anomaly``).

    Args:
        entries: the label index entry of every image.
        ids: the images kept to measure the worker scored (``kept_ids``).
        scores: the image scores of the version.
        normal: the id of the Normal class.
        groups: the physical part of each image kept to measure (``part_groups``).
        threshold: the threshold of the version.

    Returns:
        The measure, with ``without_score``: the images kept to measure the worker could not read.
    """
    abnormal = [getattr(entries.get(image_id), "reference", None) != normal for image_id in ids]
    measured = measure_anomaly(
        [scores[image_id] for image_id in ids],
        abnormal,
        [groups.get(image_id, image_id) for image_id in ids],
        threshold,
    )
    measured["without_score"] = sum(1 for entry in entries.values() if kept_to_measure(entry)) - len(ids)
    return measured


def keep_maps(out: Path, target: Path, ids: Sequence[str]) -> None:
    """Keep the score maps of some images a version scored, in its folder (never another image's).

    Args:
        out: the output folder of the worker.
        target: the version folder.
        ids: the images.
    """
    maps = target / MAPS_FOLDER
    maps.mkdir(exist_ok=True)
    for image_id in ids:
        source = out / "anomaly" / f"{image_id}.npy"
        if source.is_file():
            shutil.copyfile(source, maps / source.name)
