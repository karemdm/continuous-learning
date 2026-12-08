"""Learn for the anomaly type (``ano-anomalydino``): the bank version, its suggestions, measure and maps.

The learning of the anomaly type is a job of kind ``learn_and_suggest`` (the same kind as classification, so
the screens, the auto-learn and the runs follow it as they are) on the lane of its device, since the worker
needs the network. Its steps, written in the run log (kind ``memory``: the bank is learned, not trained):

1. **Reading** the images: the examples are the labels a person made, corrected or confirmed
   (``Labels.support``): the images labelled **Normal** build the bank, the images labelled with a defect
   class are scored by it (they are never in the bank, so their scores are out of sample). It needs
   ``MIN_NORMAL_TO_LEARN`` (1) Normal image; ``MIN_NORMAL`` (5) for a threshold, below which nothing is
   suggested (``learn_state`` says so with ``need_normal`` and ``need_normal_for_suggestions``).
2. **Learning** what Normal looks like: the worker ``fit`` keeps the patch tokens of the Normal images and
   scores each one leaving out its **whole physical part** (``leave_out_groups``), not only its
   near-duplicates: two views of one part look alike without being near-duplicates, so the bank of the other
   views would make its score low and the threshold and the levels too optimistic for a part never seen.
3. **Measuring**: the worker ``predict`` scores the images nobody labelled (those kept to measure among them)
   and the defect images; ``ml/anomaly/anomaly.py`` chooses the threshold and the levels from the
   out-of-sample answers, weighted by the share of defect images expected among the images to predict
   (estimated from their scores, never from those kept to measure), and measures the image AUROC on the
   images kept to measure, with the shares at the threshold (defects found, Normal images flagged) and their
   Wilson intervals.
4. **Writing** the suggestions: every image nobody labelled, but the ones kept to measure, gets the side and
   the level of ``ml/anomaly/anomaly.py`` and a class (``defect_class_of``); its score map is kept with the
   version (``maps/<image id>.npy``, float16 patch grid). The images kept to measure get no suggestion, no
   level and no map. A person's label is never touched (``Labels.suggest_many`` skips a labelled image). A
   rejection weighs on the suggestion of its image only (``review.side_rejections``): a rejected "abnormal"
   is suggested Normal, a rejected Normal its defect class, both at most Uncertain, and the card counts
   those images in ``rejections``. A rejection is never an example: the bank is only the images a person
   labelled Normal, and the measure reads the scores, never the suggestions. The version also keeps the
   score of each image kept to measure (``reference_scores.json``, never shown), which Compare reads
   (``ml/anomaly/compare_anomaly.py``). The most useful order (``ml/anomaly/anomaly_order.py``, on the
   global embeddings the worker wrote with the scores, never with an image kept to measure) is kept only
   while ``WRITES_ORDER`` is on; it is off because the replay found no saving against random order.

The card (``models/m<N>/card.json``) has the artefact ``bank`` (``bank.npz``), the levels (cut points, the
leave-one-out scores' median and threshold), the measure and the Normal images whose leave-one-out score is
above the threshold (bank hygiene: a defect labelled Normal widens the bank).
"""

import json
import shutil
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

from continuous_learning.core.errors import AppError
from continuous_learning.core.errors_ml import FamilyNotTrainable, FamilyParamsInvalid, NotEnoughNormal
from continuous_learning.core.scheduler import Job, JobContext, Scheduler
from continuous_learning.core.storage import JsonObject
from continuous_learning.core.workspace import now_iso
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.classes.label_index import LabelEntry
from continuous_learning.labeling.classes.review import shown_level_counts, side_rejections
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.anomaly.anomaly import (
    ABNORMAL,
    MIN_NORMAL,
    Levels,
    calibrate_levels,
    level_of,
    map_values,
    measure_auroc,
)
from continuous_learning.ml.anomaly.anomaly_order import anomaly_order
from continuous_learning.ml.anomaly.compare_anomaly import write_reference_scores
from continuous_learning.ml.components import Component, Components, Variant
from continuous_learning.ml.detect import licences_of
from continuous_learning.ml.devices import AUTO, DeviceProbe, device_kind, resolve_device
from continuous_learning.ml.families import Families, Family, check_ready, resolve_params, runnable_kinds
from continuous_learning.ml.finetune import (
    data_fingerprint,
    items_of,
    open_entries,
    version_card,
    worker_spec,
)
from continuous_learning.ml.groups import load_groups
from continuous_learning.ml.heads import LEVELS, UNCERTAIN, wilson_lower
from continuous_learning.ml.learn import IMAGES_UNIT, LEARN, LEARNING, MEASURING, READING, WRITING, LearnState
from continuous_learning.ml.measure import MEASURED
from continuous_learning.ml.models import list_cards, reserve_number, version_dir, write_card
from continuous_learning.ml.ranking import pool_of
from continuous_learning.ml.runner import Limits, run_worker
from continuous_learning.ml.self_check import run_dir
from continuous_learning.ml.versions import (
    CANCELLED,
    DONE,
    FAILED,
    MEMORY_RUN,
    RUNNING,
    TRAIN_ORIGIN,
    RunLog,
    write_answers,
    write_order,
    writes_suggestions,
)
from continuous_learning.ml.weights import DownloadCancelled, ensure_weights, require_consent_all
from continuous_learning.projects.project_models import ANOMALY, Project, require_type

ANOMALY_FAMILY = "ano-anomalydino"  # the family of a learning of the anomaly type that names none
ANOMALY_FUNCTIONALITY = "anomaly"
MIN_NORMAL_TO_LEARN = 1  # Normal images the bank needs
NEED_NORMAL = "need_normal"  # reasons of ``learn_state``
NEED_NORMAL_FOR_SUGGESTIONS = "need_normal_for_suggestions"
BANK_FILE = "bank.npz"
VECTORS_FILE = "vectors.npy"  # the global embeddings the worker writes with the scores (``predict``)
NORMAL_VECTORS_FILE = "normal_vectors.npy"  # the same for the Normal images of the bank (``fit``)
# The most useful order is kept only when it saves labels against random order; the replay of
# tools/eval/anomaly/order.py did not, so the version keeps none (docs/models/anomaly.md)
WRITES_ORDER = False
MAPS_FOLDER = "maps"  # in the version folder: the score map of every image it suggested for
OUT = "out"
SHARE_Z = (
    1.959964  # the Wilson interval of the shares at the threshold: 95%, the confidence of ``measure.py``
)
BY_PART = "part"  # how the leave-one-out scores were made: what was left out with each Normal image
BY_NEAR_DUPLICATE = "near_duplicate"
BY_IMAGE = "image"


def normal_class(project: Project, annotation_type: str = ANOMALY) -> str:
    """Give the id of the reserved Normal class of the anomaly type.

    Args:
        project: the project.
        annotation_type: the annotation type.

    Returns:
        The class id.

    Raises:
        StopIteration: never for a type made by the app (it always has Normal).
    """
    return next(item.id for item in project.classes_of(annotation_type) if item.reserved)


def minimum_normal(family: Family) -> int:
    """Give the Normal images a family needs to learn.

    Args:
        family: the family.

    Returns:
        ``needs.min_per_class`` of the manifest (0 for a family that works from its prompts alone, such as
        ``ano-winclip``), ``MIN_NORMAL_TO_LEARN`` when it names none.
    """
    return max(0, int(family.needs.get("min_per_class", MIN_NORMAL_TO_LEARN)))


def learn_state(
    images: Images,
    labels: Labels,
    project_id: str,
    annotation_type: str = ANOMALY,
    minimum: int = MIN_NORMAL_TO_LEARN,
) -> LearnState:
    """Say whether the anomaly type can learn, can suggest, and how far it is from its last version.

    Args:
        images: the image store (it knows the project folder).
        labels: the label store.
        project_id: the project.
        annotation_type: the annotation type.
        minimum: the Normal images the chosen family needs (``minimum_normal``).

    Returns:
        The state: ``can_learn`` from ``minimum`` Normal images; ``reason`` ``need_normal`` before
        it (``needed`` Normal images more), ``need_normal_for_suggestions`` while there are fewer than
        ``MIN_NORMAL`` (no threshold, so no suggestion), else None. ``per_class`` counts images.

    Raises:
        ProjectNotFound: if the project does not exist.
        TypeNotFound: if the project does not have the annotation type.
    """
    project = images.projects.get(project_id)
    require_type(project, annotation_type)
    support = labels.support(project_id, annotation_type=annotation_type)
    counts = Counter(support.values())
    per_class = {item.id: counts.get(item.id, 0) for item in project.classes_of(annotation_type)}
    normal = per_class.get(normal_class(project, annotation_type), 0)
    cards = list_cards(images.projects.path_of(project_id), annotation_type)
    last = cards[-1] if cards else None
    learned = 0 if last is None else int(last["support"]["n"])
    reason, needed = None, None
    if normal < minimum:
        reason, needed = NEED_NORMAL, minimum - normal
    elif normal < MIN_NORMAL and minimum > 0:
        reason, needed = NEED_NORMAL_FOR_SUGGESTIONS, MIN_NORMAL - normal
    return LearnState(
        support=len(support),
        per_class=per_class,
        classes_ready=sum(1 for count in per_class.values() if count > 0),
        can_learn=normal >= minimum,
        latest=None if last is None else int(last["number"]),
        new_since_last=0 if last is None else max(0, len(support) - learned),
        unit=IMAGES_UNIT,
        min_classes=minimum,
        reason=reason,
        needed=needed,
    )


def folders_are_parts(folders: Sequence[str]) -> bool:
    """Tell whether the import folders of the Normal images look like physical parts, not like classes.

    A dataset kept one folder per part (``kos01/Part0.jpg`` ... ``kos01/Part7.jpg``) spreads its Normal images
    over many folders; one kept one folder per class puts them all in one (``MT_Free``). Folders count as
    parts when the Normal images come from at least ``MIN_NORMAL`` folders and no folder holds half of them,
    so that leaving a folder out still leaves most of the bank.

    Args:
        folders: the import folder of each Normal image.

    Returns:
        True when the folders are parts.
    """
    counts = Counter(folders)
    return len(counts) >= MIN_NORMAL and max(counts.values()) * 2 < len(folders)


def root_of(parent: dict[str, str], item: str) -> str:
    """Find the representative of an item in a union-find forest, halving the path on the way.

    Args:
        parent: item to its parent (a root is its own parent).
        item: the item.

    Returns:
        Its root.
    """
    while parent[item] != item:
        parent[item] = parent[parent[item]]
        item = parent[item]
    return item


def joined(ids: Sequence[str], keys: Sequence[Mapping[str, str]]) -> dict[str, str]:
    """Join the images that share a value of any key (connected components), named by their smallest id.

    Args:
        ids: the images.
        keys: maps of image id to a value; an image missing from a map shares nothing through it.

    Returns:
        Image id to the smallest id of its component.
    """
    parent = {image_id: image_id for image_id in ids}
    for key in keys:
        first: dict[str, str] = {}
        for image_id in ids:
            value = key.get(image_id)
            if value is None:
                continue
            if value in first:
                a, b = root_of(parent, first[value]), root_of(parent, image_id)
                parent[max(a, b)] = min(a, b)
            else:
                first[value] = image_id
    return {image_id: root_of(parent, image_id) for image_id in ids}


def leave_out_groups(
    ids: Sequence[str], folders: Mapping[str, str], near: Mapping[str, str]
) -> tuple[dict[str, str], str]:
    """Give what is left out with each Normal image when it is scored against the others.

    The whole physical part: the images of its import folder when the folders are parts
    (``folders_are_parts``), joined with its near-duplicates. When that leaves a single group (nothing to
    compare with), the near-duplicates alone; then the image alone.

    Args:
        ids: the Normal images.
        folders: the import folder of each.
        near: the near-duplicate group of each (``ml/groups.py``); an image without one is its own group.

    Returns:
        Image id to its group, and how it was made: ``part``, ``near_duplicate`` or ``image``.
    """
    choices: list[tuple[str, list[Mapping[str, str]]]] = []
    if folders_are_parts([folders.get(image_id, "") for image_id in ids]):
        choices.append((BY_PART, [folders, near]))
    choices.append((BY_NEAR_DUPLICATE, [near]))
    for name, keys in choices:
        groups = joined(ids, keys)
        if len(set(groups.values())) >= 2:
            return groups, name
    return {image_id: image_id for image_id in ids}, BY_IMAGE


def part_groups(
    ids: Sequence[str], folders: Mapping[str, str], near: Mapping[str, str], by_part: bool
) -> dict[str, str]:
    """Give the physical part of each image kept to measure, the group its resampling keeps whole.

    The same rule as ``leave_out_groups``: when the scores were made leaving out whole parts (the import
    folders are parts) an image belongs to its import folder joined with its near-duplicates; else to its
    near-duplicates alone (an image without a group is its own).

    Args:
        ids: the images.
        folders: the import folder of each.
        near: the near-duplicate group of each (``ml/groups.py``).
        by_part: whether the import folders are the parts (``left_out`` of the card is ``part``).

    Returns:
        Image id to its group.
    """
    if by_part:
        return joined(ids, [folders, near])
    return {image_id: near.get(image_id, image_id) for image_id in ids}


def parts_were_used(project_dir: Path, annotation_type: str, numbers: Sequence[int]) -> bool:
    """Tell whether a version left out whole parts (the import folders) when it scored the Normal images.

    Args:
        project_dir: the project folder.
        annotation_type: the annotation type.
        numbers: the versions.

    Returns:
        True when the bank of one of them was left out by ``part``.

    Raises:
        ModelNotFound: if a version does not exist.
    """
    return any(
        version_card(project_dir, annotation_type, number).get("bank", {}).get("left_out") == BY_PART
        for number in numbers
    )


@dataclass(frozen=True)
class AnomalyChoice:
    """What a learning of the anomaly type runs: family, variant, network, device and parameters.

    Attributes:
        family: the family.
        variant: the variant of the manifest.
        component: the backbone component.
        component_variant: its variant.
        device: the resolved device.
        params: the resolved parameters.
        extras: the other files the variant downloads (``extra_components``: ``component:variant``), such as
            the images EfficientAD trains against.
    """

    family: Family
    variant: dict[str, Any]
    component: Component
    component_variant: Variant
    device: str
    params: dict[str, Any]
    extras: tuple[tuple[Component, Variant], ...] = ()


def choose(
    families: Families,
    devices: DeviceProbe,
    components: Components,
    family_id: str = ANOMALY_FAMILY,
    variant_id: str | None = None,
    device: str = AUTO,
    params: dict[str, Any] | None = None,
) -> AnomalyChoice:
    """Resolve the family, variant, backbone, device and parameters of a learning of the anomaly type.

    Args:
        families: the family catalogue.
        devices: the device probe.
        components: the component catalogue.
        family_id: the family (an anomaly family whose ``fit`` and ``predict`` run in a worker).
        variant_id: the variant, or None for the default of the device kind.
        device: ``auto`` or a device id.
        params: the parameter values given.

    Returns:
        The choice. A variant names its backbone variant with ``component_variant`` (``component:variant``),
        else the backbone variant of the same id.

    Raises:
        FamilyNotFound: if the family does not exist.
        FamilyNotTrainable: if it is not an anomaly family run by a worker.
        DeviceUnavailable: if the device was not detected.
        FamilyNotInstalled: if a module is missing.
        FamilyParamsInvalid: if a parameter or the variant is not allowed.
        ComponentNotFound: if the backbone or its variant is not in the catalogue.
    """
    family = families.get(family_id)
    operations = family.operations
    if (
        family.functionality != ANOMALY_FUNCTIONALITY
        or not family.components
        or operations.get("fit", {}).get("where") != "worker"
        or operations.get("predict", {}).get("where") != "worker"
    ):
        raise FamilyNotTrainable(family.id)
    probe = devices.get()
    resolved = resolve_device(device, probe, runnable_kinds(family))
    check_ready(family, probe, resolved)
    kind = device_kind(resolved)
    values = resolve_params(family, params or {}, kind)
    if variant_id is None:
        variant = next((item for item in family.variants if kind in item.get("default_for", [])), None)
        variant = variant or family.variants[0]
    else:
        variant = next((item for item in family.variants if item["id"] == variant_id), {})
        if not variant:
            raise FamilyParamsInvalid(family.id, "variant")
    named, _, inner = str(variant.get("component_variant", "")).partition(":")
    component = components.get(named or family.components[0])
    extras = []
    for name in variant.get("extra_components", []):
        extra_id, _, extra_variant = str(name).partition(":")
        extra = components.get(extra_id)
        extras.append(
            (extra, extra.variant(extra_variant) if extra_variant else extra.default_variant(resolved))
        )
    return AnomalyChoice(
        family,
        variant,
        component,
        component.variant(inner or str(variant["id"])),
        resolved,
        values,
        tuple(extras),
    )


def component_spec(
    weights: Path | None, choice: AnomalyChoice, extras: dict[str, Path] | None = None
) -> JsonObject:
    """Describe the backbone for the worker.

    Args:
        weights: the cached pretrained weights (None for a network without a download).
        choice: the learning choice.
        extras: the cached files of the extra components, by component id.

    Returns:
        ``{id, variant, model, weights, mean, std, interpolation}``, and ``extras`` (component id to path)
        when the variant has any.
    """
    preprocessing = choice.component.preprocessing
    found: JsonObject = {"extras": {name: str(path) for name, path in extras.items()}} if extras else {}
    return {
        **found,
        "id": choice.component.id,
        "variant": choice.component_variant.id,
        "model": choice.component_variant.model,
        "weights": None if weights is None else str(weights),
        "mean": preprocessing["mean"],
        "std": preprocessing["std"],
        "interpolation": preprocessing["interpolation"],
    }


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
        "low": round(low, 4),
        "high": round(high, 4),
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
    """Give the most useful order of the images a version scored (``ml/anomaly/anomaly_order.py``).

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


def anomaly_run(annotation_type: str, choice: AnomalyChoice, support: int, origin: str) -> JsonObject:
    """Give the first run log of a learning of the anomaly type.

    Args:
        annotation_type: the annotation type.
        choice: the learning choice.
        support: the examples it starts from.
        origin: ``train`` or ``auto``.

    Returns:
        The log, ``running`` at its first step.
    """
    return {
        "type": annotation_type,
        "kind": MEMORY_RUN,
        "origin": origin,
        "family": choice.family.id,
        "variant": choice.variant["id"],
        "device": choice.device,
        "params": choice.params,
        "state": RUNNING,
        "step": READING,
        "started": now_iso(),
        "support": {"images": support},
        "model": None,
    }


def worker_op(
    python: Path,
    choice: AnomalyChoice,
    op: str,
    component: JsonObject,
    inputs: JsonObject,
    folder: Path,
    context: JobContext,
    limits: Limits | None,
) -> JsonObject | None:
    """Run one operation of the worker.

    Args:
        python: the ML Python.
        choice: the learning choice.
        op: ``fit`` or ``predict``.
        component: the backbone (``component_spec``).
        inputs: the inputs of the operation.
        folder: the run folder (the worker writes in its ``out``).
        context: the job context.
        limits: the watchdog times.

    Returns:
        The result of the worker, or None when the job was cancelled.
    """
    spec = worker_spec(
        context.job_id,
        choice.family,
        str(choice.variant["id"]),
        choice.device,
        op,
        choice.params,
        component,
        inputs,
    )
    outcome = run_worker(python, spec, folder, context, limits)
    if outcome.cancelled or context.cancelled():
        return None
    return outcome.result


def run_learn(
    images: Images,
    labels: Labels,
    python: Path,
    project_id: str,
    annotation_type: str,
    choice: AnomalyChoice,
    limits: Limits | None,
    context: JobContext,
    consent: bool = False,
    origin: str = TRAIN_ORIGIN,
) -> JsonObject:
    """Run a learning of the anomaly type (the function the scheduler calls).

    Args:
        images: the image store.
        labels: the label store.
        python: the ML Python.
        project_id: the project.
        annotation_type: the annotation type.
        choice: the family, variant, backbone, device and parameters.
        limits: the watchdog times; None uses the defaults.
        context: the job context.
        consent: whether the person agreed to download the weights of the backbone.
        origin: ``train`` (a person asked) or ``auto``; it goes in the run log.

    Returns:
        What ``learn_steps`` returns. The run log (kind ``memory``) is written at the start, at each step and
        at the end, ``failed`` with the code of the error; the run folder is always removed.

    Raises:
        NotEnoughNormal: if no image is labelled Normal when the job starts.
    """
    project_dir = images.projects.path_of(project_id)
    support = labels.support(project_id, annotation_type=annotation_type)
    log = RunLog(project_dir, context.job_id, anomaly_run(annotation_type, choice, len(support), origin))
    log.write()
    folder = run_dir(images.projects.workspace.root, context.job_id)
    try:
        result = learn_steps(
            images, labels, python, project_id, annotation_type, choice, limits, context, consent, log, folder
        )
    except AppError as error:
        log.write(state=FAILED, finished=now_iso(), error=error.code)
        raise
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    if result["cancelled"]:
        log.write(state=CANCELLED, finished=now_iso())
    else:
        log.write(state=DONE, finished=now_iso(), model=result["model"])
    return result


def learn_steps(
    images: Images,
    labels: Labels,
    python: Path,
    project_id: str,
    annotation_type: str,
    choice: AnomalyChoice,
    limits: Limits | None,
    context: JobContext,
    consent: bool,
    log: RunLog,
    folder: Path,
) -> JsonObject:
    """Learn the bank, measure, write the version, its maps and its suggestions, naming each step in the log.

    Args:
        images: the image store.
        labels: the label store.
        python: the ML Python.
        project_id: the project.
        annotation_type: the annotation type.
        choice: the learning choice.
        limits: the watchdog times.
        context: the job context.
        consent: whether the person agreed to download the weights.
        log: the run log.
        folder: the run folder.

    Returns:
        ``{cancelled, model, type, family, support, levels, suggested, measure, seconds}``; only ``cancelled``
        after a cancel.

    Raises:
        NotEnoughNormal: if no image is labelled Normal.
    """
    started = time.monotonic()
    root = images.projects.workspace.root
    project_dir = images.projects.path_of(project_id)
    project = images.projects.get(project_id)
    normal = normal_class(project, annotation_type)
    support = labels.support(project_id, annotation_type=annotation_type)
    normal_ids = [image_id for image_id, class_id in support.items() if class_id == normal]
    defects = {image_id: class_id for image_id, class_id in support.items() if class_id != normal}
    if len(normal_ids) < minimum_normal(choice.family):
        raise NotEnoughNormal(len(normal_ids), minimum_normal(choice.family))
    records = images.load(project_id)
    found = load_groups(project_dir)
    near = {} if found is None else found.by_image
    folders = {image_id: records[image_id].group for image_id in normal_ids if image_id in records}
    groups, left_out = leave_out_groups(normal_ids, folders, near)
    entries = open_entries(labels, project_id, annotation_type)
    todo = [image_id for image_id, entry in entries.items() if entry is None or entry.class_id is None]
    try:
        weights = ensure_weights(
            root, choice.component, choice.component_variant, consent, context.progress, context.cancelled
        )
        extra_files = {}
        for extra, extra_variant in choice.extras:
            found_file = ensure_weights(
                root, extra, extra_variant, consent, context.progress, context.cancelled
            )
            if found_file is not None:
                extra_files[extra.id] = found_file
    except DownloadCancelled:
        return {"cancelled": True}
    component = component_spec(weights, choice, extra_files)
    log.write(step=LEARNING)
    bank_items = [
        {**item, "group": groups[str(item["id"])]} for item in items_of(images, project_id, normal_ids)
    ]
    fitted = worker_op(python, choice, "fit", component, {"images": bank_items}, folder, context, limits)
    if fitted is None:
        return {"cancelled": True}
    out = folder / OUT
    leave_one_out = read_scores(out, "normal_scores.npy", "normal_ids.json")
    vectors = read_vectors(out, NORMAL_VECTORS_FILE, bank_ids(out))
    log.write(step=MEASURING)
    inputs: JsonObject = {
        "images": items_of(images, project_id, [*todo, *defects]),
        "bank": str(out / BANK_FILE),
    }
    if worker_op(python, choice, "predict", component, inputs, folder, context, limits) is None:
        return {"cancelled": True}
    scores = read_scores(out, "image_scores.npy", "ids.json")
    vectors.update(read_vectors(out, VECTORS_FILE, list(scores)))
    to_predict = [
        image_id for image_id in todo if not kept_to_measure(entries.get(image_id)) and image_id in scores
    ]
    levels = calibrate_levels(
        list(leave_one_out.values()),
        [scores[image_id] for image_id in defects if image_id in scores],
        [scores[image_id] for image_id in to_predict],
    )
    threshold = levels.threshold.value
    measured_ids = kept_ids(entries, todo, scores)
    measure_folders = {image_id: records[image_id].group for image_id in measured_ids if image_id in records}
    parts = part_groups(measured_ids, measure_folders, near, left_out == BY_PART)
    measured = measure_kept(entries, measured_ids, scores, normal, parts, threshold)
    log.write(step=WRITING)
    number = reserve_number(project_dir)
    target = version_dir(project_dir, number)
    shutil.copyfile(out / BANK_FILE, target / BANK_FILE)
    suggested_ids = [] if threshold is None else to_predict
    defect_classes = [item.id for item in project.classes_of(annotation_type) if not item.reserved]
    nearest = nearest_defects(vectors, suggested_ids, defects) if len(defect_classes) > 1 else {}
    guesses = [
        (
            image_id,
            guess_of(
                scores[image_id],
                levels,
                normal,
                defect_class_of(image_id, defect_classes, nearest),
                number,
                context.job_id,
            ),
        )
        for image_id in suggested_ids
    ]
    keep_maps(out, target, suggested_ids)
    rejected = {
        image_id: side_rejections(entry.rejected, defect_classes)
        for image_id, entry in entries.items()
        if entry is not None and entry.rejected
    }
    counts = shown_level_counts(dict(guesses), rejected)
    licences, research_only = licences_of(choice.family)
    per_class = {name: int(count) for name, count in sorted(Counter(support.values()).items())}
    card: JsonObject = {
        "type": annotation_type,
        "family": choice.family.id,
        "family_version": choice.family.version,
        "approach": choice.family.approach,
        "created": now_iso(),
        "job": context.job_id,
        "variant": choice.variant["id"],
        "params": choice.params,
        "artefact": {"kind": "bank", "files": [BANK_FILE], "bytes": (target / BANK_FILE).stat().st_size},
        "support": {
            "n": len(support),
            "per_class": per_class,
            "normal": len(normal_ids),
            "defect": len(defects),
            "fingerprint": data_fingerprint(choice.family.id, str(choice.variant["id"]), support),
        },
        "bank": {
            "normal_images": int(fitted.get("normal_images") or 0),
            "grid": fitted.get("grid"),
            "foreground_mask": bool(fitted.get("foreground_mask")),
            "left_out": left_out,
            "groups": len(set(groups.values())),
        },
        "levels": levels.to_json(),
        "normal_above_threshold": sorted(
            image_id
            for image_id, value in leave_one_out.items()
            if threshold is not None and value > threshold
        ),
        "suggested": {"n": len(guesses), **{level: counts.get(level, 0) for level in LEVELS}},
        "rejections": sum(1 for image_id in suggested_ids if rejected.get(image_id)),
        "measure": measured,
        "env": {"device": choice.device},
        "licences": licences,
        "research_only": research_only,
        "seconds": round(time.monotonic() - started, 2),
    }
    write_card(project_dir, number, card, list(support))
    write_answers(project_dir, number, dict(guesses))
    write_reference_scores(project_dir, number, {image_id: scores[image_id] for image_id in measured_ids})
    if WRITES_ORDER:
        ordered = order_of(
            to_predict, scores, dict(guesses), levels, vectors, (normal_ids, list(defects)), near, number
        )
        if ordered:
            write_order(project_dir, number, ordered)
    written = 0
    if writes_suggestions(project_dir, annotation_type, number):
        written = labels.suggest_many(project_id, iter(guesses), annotation_type=annotation_type)
    return {
        "cancelled": False,
        "model": number,
        "type": annotation_type,
        "family": choice.family.id,
        "support": len(support),
        "levels": {level: counts.get(level, 0) for level in LEVELS},
        "suggested": written,
        "measure": measured,
        "seconds": card["seconds"],
    }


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
    """Keep the score maps of the images a version suggested for, in its folder (never another image's).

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


def submit_learn(
    scheduler: Scheduler,
    images: Images,
    labels: Labels,
    families: Families,
    devices: DeviceProbe,
    components: Components,
    project_id: str,
    annotation_type: str = ANOMALY,
    family_id: str = ANOMALY_FAMILY,
    variant_id: str | None = None,
    device: str = AUTO,
    params: dict[str, Any] | None = None,
    limits: Limits | None = None,
    consent: bool = False,
    origin: str = TRAIN_ORIGIN,
) -> Job:
    """Queue a learning of the anomaly type on the lane of its device.

    Args:
        scheduler: the job queue.
        images: the image store.
        labels: the label store.
        families: the family catalogue.
        devices: the device probe.
        components: the component catalogue.
        project_id: the project.
        annotation_type: the annotation type.
        family_id: the anomaly family.
        variant_id: the variant, or None for the default of the device.
        device: ``auto`` or a device id.
        params: parameter values; the defaults of the device fill the rest.
        limits: the watchdog times; None uses the defaults.
        consent: whether the person agreed to download the weights of the backbone.
        origin: ``train`` (a person asked, the default) or ``auto``.

    Returns:
        The queued ``learn_and_suggest`` job; the one already waiting or running for the same learning, if
        any.

    Raises:
        ProjectNotFound: if the project does not exist.
        TypeNotFound: if the project does not have the annotation type.
        NotEnoughNormal: if no image is labelled Normal.
        FamilyNotTrainable: if the family is not an anomaly family run by a worker.
        WeightsConsentRequired: if the weights must be downloaded and ``consent`` is false.
    """
    needed = minimum_normal(families.get(family_id))
    state = learn_state(images, labels, project_id, annotation_type, needed)
    if not state.can_learn:
        normal = normal_class(images.projects.get(project_id), annotation_type)
        raise NotEnoughNormal(state.per_class.get(normal, 0), needed)
    choice = choose(families, devices, components, family_id, variant_id, device, params)
    require_consent_all(
        scheduler.workspace.root,
        [(choice.component, choice.component_variant), *choice.extras],
        consent,
    )
    run = partial(
        run_learn,
        images,
        labels,
        Path(devices.python),
        project_id,
        annotation_type,
        choice,
        limits,
        consent=consent,
        origin=origin,
    )
    job_params: dict[str, str] = {
        "type": annotation_type,
        "family": choice.family.id,
        "variant": str(choice.variant["id"]),
        "device": choice.device,
        "resolution": str(choice.params.get("resolution", "")),
    }
    if origin != TRAIN_ORIGIN:
        job_params["origin"] = origin
    twin = scheduler.find_active(LEARN, project_id, job_params)
    if twin is not None:
        return twin
    return scheduler.submit(LEARN, run, project_id, job_params, lane=choice.device)
