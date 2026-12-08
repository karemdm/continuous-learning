"""Segmentation jobs: ``ml_train`` makes a version of the polygons and masks, ``ml_predict`` refreshes it.

A segmentation family (``functionality: segmentation``) declares its output (``produces``): separate objects
(``instance_masks``, files ``instances/<image id>.npz``) or the class of each pixel (``region_probs``, files
``regions/<image id>.npz``), docs/models/README.md 2.3. It runs in the ML Python on the lane of its
device; the server prepares the data, follows the protocol and keeps the results. NumPy only here.

**Train** (``submit_train``, then ``run_train``), as for detection (``ml/detection/detect.py``):

1. **Data**: the dataset view of masks (``Labels.shape_dataset``: the polygons and masks of the images marked
   complete, never a reference), restricted to the classes with at least ``needs.min_per_class`` objects
   (``ml/segmentation/mask_data.py``); polygons become mask files when the manifest asks
   (``needs.rasterise``).
2. **Split** by the main class and the near-duplicate group of each image (``ml/split.py``).
3. **Worker** ``fit``: learns, then writes the prediction folders ``validation.<output>/`` and ``<output>/``
   (every image nobody labelled, the reference images among them) and its artefact in ``weights/``.
4. **Files**: read one image at a time and checked by the core (``ml/segmentation/mask_predictions.py``):
the score
   threshold and the mask NMS per class for objects; the threshold per class and the stretch to the image for
   regions (the pixels of a class become one region).
5. **Levels**: the score from which a suggestion is *Likely* is calibrated on the validation images with the
   rule of ``ml/detection/box_levels.py`` (a mask is right when it overlaps a reference mask of its class by
   IoU 0.5; a region when its pixels do, against the union of the objects of the class), counted only where
   a wrong guess would be seen: the images marked complete and the classes marked absent. A family whose
   regions are hard masks (``provides_scores: false``) has no score, so every region is *Uncertain*.
6. **Measure**: the reference images still in the evaluation are measured on the predictions the worker wrote
   for them (``ml/segmentation/segment_measure.py``): mask mAP50 for objects, mIoU for regions, with the
   intervals of the group bootstrap; the views of the worst images are kept next to the card.
7. **Version**: ``models/m<N>/`` gets the artefact, the answers (``answers.json``: per image the class, score,
   level, box and area of each suggestion, no pixels) and the immutable card. While no version was made
   current (the live loop) the answers are written as suggestions of kind ``mask`` or ``region``; once a
   person made one current only that version writes them. The most useful order of a version of regions with
   scores (``ml/segmentation/region_order.py``, most uncertain cells first) is kept only while
   ``WRITES_ORDER`` is on; it is off because the replay found no steady saving against random order.

**Predict** (``submit_predict``): the current version runs again on the images nobody labelled and writes
their suggestions; a cancel keeps what was there.
"""

import shutil
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

from continuous_learning.core.errors import AppError
from continuous_learning.core.errors_ml import ModelNotCurrent, ModelNotPredictable, NotEnoughExamples
from continuous_learning.core.scheduler import Job, JobContext, Scheduler
from continuous_learning.core.storage import JsonObject
from continuous_learning.core.workspace import now_iso
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.classes.filters import ensure_shape_type
from continuous_learning.labeling.classes.label_index import LabelEntry
from continuous_learning.labeling.labels import Labels
from continuous_learning.labeling.shapes.geometry import Mask
from continuous_learning.labeling.shapes.mask_review import KIND_MASK, KIND_REGION, MaskGuess
from continuous_learning.ml.catalog.families import Families, Family, check_ready, runnable_kinds
from continuous_learning.ml.catalog.self_check import run_dir
from continuous_learning.ml.catalog.weights import require_consent_all
from continuous_learning.ml.detection.box_data import (
    VIEW_FILE,
    BoxSupport,
    main_class,
    view_lines,
    write_view,
)
from continuous_learning.ml.detection.box_levels import (
    LEVEL_RULE,
    calibration_outcomes,
    level_of,
    score_calibration,
)
from continuous_learning.ml.detection.box_matching import MAX_DETECTIONS
from continuous_learning.ml.detection.detect import licences_of
from continuous_learning.ml.detection.detect_choice import (
    DINO_ROLE,
    MATCHING,
    DetectChoice,
    choose,
    component_specs,
)
from continuous_learning.ml.detection.detect_inputs import cache_inputs, keep_sam_cache
from continuous_learning.ml.detection.detect_state import held_back, to_suggest
from continuous_learning.ml.detection.finetune import MEASURE, PREDICT, TRAIN, EpochLog, version_card
from continuous_learning.ml.detection.finetune_choice import FINETUNE, data_fingerprint, worker_spec
from continuous_learning.ml.detection.finetune_data import items_of, open_entries
from continuous_learning.ml.embeddings.heads import LIKELY, UNCERTAIN, finite_or_none
from continuous_learning.ml.envs.devices import AUTO, DeviceProbe, resolve_device
from continuous_learning.ml.groups import load_groups
from continuous_learning.ml.learning.learn import OBJECTS_UNIT, LearnState
from continuous_learning.ml.models import (
    list_cards,
    read_support,
    reserve_number,
    version_dir,
    write_card,
    write_measure,
)
from continuous_learning.ml.patch_cache import enforce_ceiling, patch_cache_folder
from continuous_learning.ml.runner import Limits, run_worker
from continuous_learning.ml.segmentation.mask_data import (
    rasterise,
    rasterised,
    reference_masks,
    trainable_masks,
)
from continuous_learning.ml.segmentation.mask_matching import (
    ImageMasks,
    MaskPrediction,
    MaskReference,
    match_image_masks,
)
from continuous_learning.ml.segmentation.mask_predictions import (
    DEFAULT_NMS_IOU,
    DEFAULT_REGION_THRESHOLD,
    DEFAULT_SCORE_THRESHOLD,
    INSTANCES_FOLDER,
    REGIONS_FOLDER,
    check_files,
    read_instances,
    read_regions,
    region_class_map,
    suppress_masks,
)
from continuous_learning.ml.segmentation.region_baseline import baseline_summary, position_prior, write_prior
from continuous_learning.ml.segmentation.region_order import region_order
from continuous_learning.ml.segmentation.segment_derived import (
    BOXES_FILE,
    Source,
    derives,
    read_source,
    source_ready,
    write_boxes,
)
from continuous_learning.ml.segmentation.segment_measure import Reading as MeasureReading
from continuous_learning.ml.segmentation.segment_measure import (
    SegmentMeasure,
    measure_reference,
    reference_images,
    write_matches,
    write_views,
)
from continuous_learning.ml.split import Split, split_support
from continuous_learning.ml.versions import (
    FINETUNE_RUN,
    TRAIN_ORIGIN,
    read_current,
    write_answers,
    write_order,
    writes_suggestions,
)
from continuous_learning.projects.project_models import SEGMENTATION, require_type

OUTPUTS: dict[str, tuple[str, str]] = {  # what a family produces -> (kind of suggestion, folder of files)
    "instance_masks": (KIND_MASK, INSTANCES_FOLDER),
    "region_probs": (KIND_REGION, REGIONS_FOLDER),
}
VALIDATION = "validation."  # the prefix of the folder of the predictions on the validation images
WEIGHTS_FOLDER = "weights"
MIN_CLASSES = 1
READING = "reading"  # the steps of a segmentation training, written in its run log as ``step``
FINDING = "finding"
MEASURING = "measuring"
WRITING = "writing"
IOU = 0.5  # the overlap from which a mask or a region is right
BASELINE_FOLDER = "baseline"  # in the run folder: the files of the position prior of a version of regions
# The most useful order of regions is kept only when it saves labels against random order; the replay of
# tools/eval/segmentation/order.py did not show a steady saving, so a version keeps none
# (docs/models/segmentation.md)
WRITES_ORDER = False

__all__ = ["OUTPUTS", "is_segmenter", "output_of", "segment_learn_state", "submit_predict", "submit_train"]


@dataclass(frozen=True)
class Reading:
    """What reading the files of a family needs: the output, the classes and the thresholds of the job.

    Attributes:
        output: ``instance_masks`` or ``region_probs``.
        folder: the folder of the files in the output folder.
        classes: the class ids of the job.
        score_threshold: the least score of an object (``score_threshold`` parameter).
        nms_iou: the mask IoU of the NMS (``nms_iou`` parameter).
        region_threshold: the least probability of a pixel with a class (``region_threshold`` parameter).
        thresholds: class id to its own threshold for regions (the others use ``region_threshold``).
        provides_scores: True when the regions are real probabilities, so they have a level.
    """

    output: str
    folder: str
    classes: Sequence[str]
    score_threshold: float
    nms_iou: float
    region_threshold: float
    thresholds: Mapping[str, float]
    provides_scores: bool

    @property
    def kind(self) -> str:
        """Give the kind of the suggestions.

        Returns:
            ``mask`` or ``region``.
        """
        return OUTPUTS[self.output][0]


def output_of(family: Family) -> str | None:
    """Give the output of a segmentation family.

    Args:
        family: the family.

    Returns:
        ``instance_masks`` or ``region_probs``, or None when the family produces neither.
    """
    return next((name for name in family.produces if name in OUTPUTS), None)


def is_segmenter(family: Family) -> bool:
    """Tell whether a family learns from masks and predicts masks or regions in a worker the core can follow.

    Args:
        family: the family.

    Returns:
        True when it is a segmentation family that learns from masks and runs ``fit`` and ``predict`` in a
        worker.
    """
    operations = family.operations
    return (
        family.functionality == SEGMENTATION
        and output_of(family) is not None
        and ("masks" in family.needs.get("data", []) or derives(family))
        and operations.get("fit", {}).get("where") == "worker"
        and operations.get("predict", {}).get("where") == "worker"
    )


def version_inputs(
    images: Images, project_id: str, annotation_type: str, family: Family, card: JsonObject, folder: Path
) -> JsonObject:
    """Give a worker what a version predicts from: its weights, or for a derived one the boxes of its source.

    Args:
        images: the image store.
        project_id: the project.
        annotation_type: the annotation type of polygons and masks.
        family: the family of the version.
        card: the card of the version.
        folder: the run folder (the boxes of a derived version are written in it).

    Returns:
        ``{weights}`` or ``{boxes}``.

    Raises:
        ModelNotFound: if the detection version a derived version points to does not exist any more.
        DetectionClassesMissing: if its classes no longer share a name with the type.
    """
    if derives(family):
        source = read_source(images, project_id, annotation_type, int(card["source"]["version"]))
        write_boxes(folder / BOXES_FILE, source)
        return {"boxes": str(folder / BOXES_FILE)}
    project_dir = images.projects.path_of(project_id)
    return {"weights": str(version_dir(project_dir, int(card["number"])) / str(card["artefact"]["files"][0]))}


def predictable(family: Family, card: JsonObject) -> bool:
    """Tell whether a version can predict again: it has weights, or it derives from a source it points to.

    Args:
        family: the family of the version.
        card: the card of the version.

    Returns:
        True when the artefact has files, or the family derives and the card names its source.
    """
    if derives(family):
        return isinstance(card.get("source"), dict)
    return bool(card.get("artefact", {}).get("files"))


def segment_learn_state(images: Images, labels: Labels, project_id: str, annotation_type: str) -> LearnState:
    """Say whether a segmentation type can learn: its objects per class and how far it is from its version.

    A class is ready with one object (the least of any segmentation family: each family asks for more with
    ``needs.min_per_class``, which the picker checks); one ready class is enough to learn.

    Args:
        images: the image store (it knows the project folder).
        labels: the label store.
        project_id: the project.
        annotation_type: the annotation type of polygons and masks.

    Returns:
        The state, with ``unit`` ``objects``: ``per_class`` counts the polygons and masks of the support and
        ``support`` its images (the ones marked complete).

    Raises:
        ProjectNotFound: if the project does not exist.
        TypeNotFound: if the project does not have the annotation type.
        TypeNotAvailable: if the label of the annotation type is not a set of polygons and masks.
    """
    view = labels.shape_dataset(project_id, annotation_type=annotation_type)
    project = images.projects.get(project_id)
    counts = Counter(str(item["class"]) for line in view for item in line["objects"])
    per_class = {item.id: counts.get(item.id, 0) for item in project.classes_of(annotation_type)}
    ready = sum(1 for count in per_class.values() if count > 0)
    cards = list_cards(images.projects.path_of(project_id), annotation_type)
    last = cards[-1] if cards else None
    learned = 0 if last is None else int(last["support"]["n"])
    return LearnState(
        support=len(view),
        per_class=per_class,
        classes_ready=ready,
        can_learn=ready >= MIN_CLASSES,
        latest=None if last is None else int(last["number"]),
        new_since_last=0 if last is None else max(0, len(view) - learned),
        unit=OBJECTS_UNIT,
        min_classes=MIN_CLASSES,
        detection_ready=source_ready(images, project_id),
    )


def mask_support(
    labels: Labels, project_id: str, annotation_type: str, family: Family, source: Source | None = None
) -> BoxSupport:
    """Read the examples a segmentation family learns from, refusing too few.

    A family that derives its masks from a detection version learns nothing: its support is the images with
    masks (they calibrate the levels) and its classes are the ones the detection version shares with the type.

    Args:
        labels: the label store.
        project_id: the project.
        annotation_type: the annotation type of polygons and masks.
        family: the family (its ``needs.min_per_class``).
        source: the detection version a derived family reads.

    Returns:
        The examples of the classes with enough objects.

    Raises:
        NotEnoughExamples: if no class has ``needs.min_per_class`` objects.
    """
    view = labels.shape_dataset(project_id, annotation_type=annotation_type)
    if source is not None:
        return BoxSupport(trainable_masks(view, 0).lines, sorted(set(source.classes.values())), {})
    minimum = int(family.needs.get("min_per_class", 1))
    support = trainable_masks(view, minimum)
    if len(support.classes) < MIN_CLASSES:
        raise NotEnoughExamples(len(support.classes), MIN_CLASSES, minimum)
    return support


def reading_of(choice: DetectChoice, classes: Sequence[str]) -> Reading:
    """Describe how to read the files of a choice.

    Args:
        choice: the family, variant, device and parameters.
        classes: the class ids of the job.

    Returns:
        The output, folder, thresholds and whether the regions have scores.
    """
    output = output_of(choice.family) or "instance_masks"
    params = choice.params
    return Reading(
        output,
        OUTPUTS[output][1],
        classes,
        float(params.get("score_threshold", DEFAULT_SCORE_THRESHOLD)),
        float(params.get("nms_iou", DEFAULT_NMS_IOU)),
        float(params.get("region_threshold", DEFAULT_REGION_THRESHOLD)),
        {str(key): float(value) for key, value in dict(params.get("class_thresholds") or {}).items()},
        choice.family.provides_scores,
    )


def guesses_of(path: Path, reading: Reading, size: tuple[int, int], threshold: float) -> list[MaskGuess]:
    """Read the file of an image and turn it into guesses with their level.

    Args:
        path: the ``.npz`` file of the image.
        reading: the output and thresholds of the job.
        size: the width and height of the image in pixels.
        threshold: the score from which a guess is Likely (infinity for none).

    Returns:
        For objects, the masks after the score threshold and the NMS, best first; for regions, the pixels of
        each class that has some, with the mean probability of its cells as the score.

    Raises:
        WorkerProtocol: if the file breaks the format.
    """
    if reading.output == "instance_masks":
        masks = read_instances(path, reading.classes, size, reading.score_threshold)
        return [
            MaskGuess(item.class_id, item.mask, item.score, level_of(item.score, threshold))
            for item in suppress_masks(masks, reading.nms_iou)
        ]
    region = read_regions(path, reading.classes)
    thresholds = {**dict.fromkeys(reading.classes, reading.region_threshold), **reading.thresholds}
    pixels = region_class_map(region, size, thresholds)
    cells_height, cells_width = region.probs.shape[1:]
    cells = region_class_map(region, (cells_width, cells_height), thresholds)
    found: list[MaskGuess] = []
    for index, class_id in enumerate(region.classes):
        mask = pixels == index
        if not mask.any():
            continue
        inside = cells == index
        plane = region.probs[index].astype(np.float64)
        score = float(plane[inside].mean() if inside.any() else plane.max())
        level = level_of(score, threshold) if reading.provides_scores else UNCERTAIN
        found.append(MaskGuess(class_id, mask, score, level))
    return found


def class_union(references: Sequence[MaskReference], class_id: str, shape: tuple[int, int]) -> Mask:
    """Join the objects of a class into the pixels of its region.

    Args:
        references: the reference masks of an image.
        class_id: the class.
        shape: ``(height, width)``.

    Returns:
        ``(height, width)`` booleans.
    """
    union = np.zeros(shape, dtype=bool)
    for item in references:
        if item.label == class_id:
            union |= item.mask
    return union


def outcomes_of(lines: Sequence[JsonObject], folder: Path, reading: Reading) -> tuple[np.ndarray, np.ndarray]:
    """Tell which guesses on the validation images are right, where a wrong guess would be seen too.

    One image at a time is in memory. A guess counts only on an image marked complete or for a class marked
    absent there, as for boxes (``box_levels.validation_outcomes``).

    Args:
        lines: the dataset view lines of the validation images (``w``, ``h``, ``objects``, ``absent``,
            ``complete``).
        folder: the folder of the predictions on them.
        reading: the output and thresholds of the job.

    Returns:
        The scores of the guesses whose outcome is known and, for each, 1 when right and 0 when wrong.
    """
    scores: list[float] = []
    right: list[int] = []
    ids = {str(line["image_id"]) for line in lines}
    present = check_files(folder, ids)
    for line in lines:
        image_id = str(line["image_id"])
        if image_id not in present:
            continue
        size = (int(line["w"]), int(line["h"]))
        guesses = guesses_of(folder / f"{image_id}.npz", reading, size, float("inf"))
        references = reference_masks(line)
        negative = set(line["absent"])
        if reading.output == "instance_masks":
            image = ImageMasks(
                image_id,
                references,
                [MaskPrediction(item.class_id, item.mask, item.score) for item in guesses],
            )
            for label in sorted({item.class_id for item in guesses}):
                best = [0.0] * len(references)
                (_, found, partner, _), _ = match_image_masks(image, label, MAX_DETECTIONS, 0.0, best)
                if line["complete"] or label in negative:
                    scores.extend(float(item) for item in found)
                    right.extend(int(item >= 0) for item in partner[0])
        else:
            for item in guesses:
                if line["complete"] or item.class_id in negative:
                    union = class_union(references, item.class_id, (size[1], size[0]))
                    inside = int(np.count_nonzero(union & item.mask))
                    overlap = inside / max(1, int(np.count_nonzero(union | item.mask)))
                    scores.append(item.score)
                    right.append(int(overlap >= IOU))
    return np.array(scores, dtype=np.float64), np.array(right, dtype=np.int64)


def summary_of(guesses: Sequence[MaskGuess], model: int, run: str) -> JsonObject:
    """Describe the answer of a version for one image, without pixels.

    Args:
        guesses: its guesses.
        model: the version.
        run: the job that predicted.

    Returns:
        ``{masks: [{class, score, level, bbox, area}], model, run}``.
    """
    masks: list[JsonObject] = []
    for item in guesses:
        rows = np.flatnonzero(item.mask.any(axis=1))
        columns = np.flatnonzero(item.mask.any(axis=0))
        height, width = item.mask.shape
        masks.append(
            {
                "class": item.class_id,
                "score": round(float(item.score), 6),
                "level": item.level,
                "bbox": [
                    round(int(columns[0]) / width, 6),
                    round(int(rows[0]) / height, 6),
                    round((int(columns[-1]) + 1 - int(columns[0])) / width, 6),
                    round((int(rows[-1]) + 1 - int(rows[0])) / height, 6),
                ],
                "area": round(int(np.count_nonzero(item.mask)) / item.mask.size, 6),
            }
        )
    return {"masks": masks, "model": model, "run": run}


def write_answers_and_suggestions(
    images: Images,
    labels: Labels,
    project_id: str,
    annotation_type: str,
    reading: Reading,
    folder: Path,
    ids: Sequence[str],
    threshold: float,
    number: int,
    run: str,
    live: bool,
) -> dict[str, JsonObject]:
    """Read the predictions one image at a time, write them as suggestions (live) and give their summaries.

    Args:
        images: the image store.
        labels: the label store.
        project_id: the project.
        annotation_type: the annotation type of polygons and masks.
        reading: the output and thresholds of the job.
        folder: the folder of the predictions.
        ids: the images the worker was asked to predict.
        threshold: the score from which a guess is Likely.
        number: the version.
        run: the job that predicted.
        live: True when the version may write suggestions.

    Returns:
        Image id to the summary of its answer (``summary_of``).

    Raises:
        WorkerProtocol: if a file breaks the format.
    """
    records = images.load(project_id)
    present = check_files(folder, ids)
    answers: dict[str, JsonObject] = {}
    for image_id in ids:
        record = records.get(image_id)
        if image_id not in present or record is None:
            continue
        guesses = guesses_of(folder / f"{image_id}.npz", reading, (record.width, record.height), threshold)
        answers[image_id] = summary_of(guesses, number, run)
        if live:
            labels.suggest_masks_many(
                project_id,
                [(image_id, guesses, number, run)],
                kind=reading.kind,
                annotation_type=annotation_type,
            )
    return answers


def level_counts(
    answers: Mapping[str, JsonObject], entries: Mapping[str, LabelEntry | None]
) -> dict[str, int]:
    """Count the suggestions per level that a person can review (the images kept to measure are left out).

    Args:
        answers: image id to the summary of its answer.
        entries: image id to label index entry.

    Returns:
        ``{likely, uncertain}``.
    """
    levels = Counter(
        str(item["level"])
        for image_id, answer in answers.items()
        if not held_back(entries.get(image_id))
        for item in answer["masks"]
    )
    return {level: levels.get(level, 0) for level in (LIKELY, UNCERTAIN)}


def reviewable_images(answers: Mapping[str, JsonObject], entries: Mapping[str, LabelEntry | None]) -> int:
    """Count the images with at least one suggestion that a person can review.

    Args:
        answers: image id to the summary of its answer.
        entries: image id to label index entry.

    Returns:
        How many images are not kept to measure and have a suggestion.
    """
    return sum(
        1 for image_id, answer in answers.items() if answer["masks"] and not held_back(entries.get(image_id))
    )


def measure_baseline(
    reading: MeasureReading,
    output: str,
    lines: Sequence[JsonObject],
    entries: Mapping[str, LabelEntry | None],
    groups: Mapping[str, str],
) -> SegmentMeasure | None:
    """Measure the position prior of the support on the reference, for context on the card of regions.

    Args:
        reading: how to read the files (its ``folder`` gets the files of the prior) and the reference.
        output: the output of the version; only ``region_probs`` has a baseline.
        lines: the dataset view the version learned from.
        entries: image id to label index entry.
        groups: image id to near-duplicate group.

    Returns:
        The measure of the prior, or None for a version of objects.
    """
    if output != "region_probs":
        return None
    prior = position_prior(lines, list(reading.classes))
    write_prior(reading.folder, reference_images(entries), reading.classes, prior)
    return measure_reference(reading, output, entries, groups, 0.0)


def run_train(
    images: Images,
    labels: Labels,
    python: Path,
    project_id: str,
    annotation_type: str,
    choice: DetectChoice,
    limits: Limits | None,
    context: JobContext,
    consent: bool = False,
    origin: str = TRAIN_ORIGIN,
) -> JsonObject:
    """Run a segmentation training (the function the scheduler calls).

    Args:
        images: the image store.
        labels: the label store.
        python: the ML Python.
        project_id: the project.
        annotation_type: the annotation type of polygons and masks.
        choice: the family, variant, device and parameters.
        limits: the watchdog times; None uses the defaults.
        context: the job context.
        consent: whether the person agreed to download the weights of the components.
        origin: ``train`` (a person asked) or ``auto``; it goes in the run log.

    Returns:
        ``{cancelled, model, type, family, variant, output, counts, measure, levels, seconds}``; only
        ``cancelled`` after a cancel.

    Raises:
        NotEnoughExamples: if no class has enough objects when the job starts.
        WorkerProtocol: if the worker wrote a file the core refuses.
    """
    started = time.monotonic()
    root = images.projects.workspace.root
    project_dir = images.projects.path_of(project_id)
    family = choice.family
    source = read_source(images, project_id, annotation_type) if derives(family) else None
    support = mask_support(labels, project_id, annotation_type, family, source)
    reading = reading_of(choice, support.classes)
    by_image = {str(line["image_id"]): line for line in support.lines}
    found_groups = load_groups(project_dir)
    groups = {} if found_groups is None else found_groups.by_image
    main = {image_id: main_class(line) for image_id, line in by_image.items()}
    seed = int(choice.params.get("seed", 0))
    if source is None:
        split = split_support(main, groups, float(choice.params.get("validation_share", 0.2)), seed)
    else:  # nothing is trained, so every image with masks is free to calibrate the levels
        split = Split([], sorted(by_image), seed, 1.0)
    log = EpochLog(
        project_dir,
        context.job_id,
        {
            "type": annotation_type,
            "family": family.id,
            "variant": choice.variant["id"],
            "device": choice.device,
            "params": choice.params,
            "state": "running",
            "started": now_iso(),
            "split": split.describe(main, groups),
            "kind": FINETUNE_RUN,
            "origin": origin,
            "support": {"images": len(support.lines), "objects": int(support.counts()["instances"])},
            "model": None,
            "step": READING,
        },
    )
    log.write()
    folder = run_dir(root, context.job_id)
    prepare: Callable[[Sequence[JsonObject]], list[JsonObject]] = (
        partial(rasterise, folder=folder) if rasterised(family.needs) else list
    )
    trained_on = prepare(view_lines(images, project_id, [by_image[i] for i in split.train], groups))
    validation = prepare(view_lines(images, project_id, [by_image[i] for i in split.validation], groups))
    write_view(folder / VIEW_FILE, trained_on)
    entries = open_entries(labels, project_id, annotation_type)
    targets = to_suggest(entries)
    inputs: JsonObject = {
        "classes": support.classes,
        "dataset": str(folder / VIEW_FILE),
        "validation": items_of(images, project_id, split.validation),
        "predict": items_of(images, project_id, targets),
    }
    if family.approach == FINETUNE:  # a family that trains picks its best epoch on the validation images
        write_view(folder / "validation.jsonl", validation)
        inputs["validation_dataset"] = str(folder / "validation.jsonl")
    component = component_specs(root, choice, consent, context)
    cache = patch_cache_folder(root, choice.params, component.get(DINO_ROLE) or {})
    if cache is not None:
        inputs["cache"] = str(cache)
    if source is not None:
        write_boxes(folder / BOXES_FILE, source)
        inputs["boxes"] = str(folder / BOXES_FILE)
        inputs.update(cache_inputs(root, choice))
        inputs.pop("cache", None)
    elif family.approach == MATCHING:  # the SAM embeddings of the support images; the regions keep masks
        inputs.update(
            {name: value for name, value in cache_inputs(root, choice).items() if name == "sam_cache"}
        )
    spec = worker_spec(
        context.job_id,
        family,
        str(choice.variant["id"]),
        choice.device,
        "fit",
        choice.params,
        component,
        inputs,
    )
    log.write(step=FINDING)
    try:
        outcome = run_worker(python, spec, folder, context, limits, log)
        result = outcome.result
        if cache is not None:
            enforce_ceiling(root, list(by_image))
        if source is not None or family.approach == MATCHING:
            keep_sam_cache(root, choice, list(by_image) if source is None else [])
        if outcome.cancelled or not result.get("trained"):
            shutil.rmtree(folder, ignore_errors=True)
            log.write(state="cancelled", finished=now_iso())
            return {"cancelled": True}
        out = folder / "out"
        scores, right = calibration_outcomes(
            outcomes_of(validation, out / f"{VALIDATION}{reading.folder}", reading)
        )
        threshold, calibration = score_calibration(scores, right)
        number = reserve_number(project_dir)
        live = writes_suggestions(project_dir, annotation_type, number)
        answers = write_answers_and_suggestions(
            images,
            labels,
            project_id,
            annotation_type,
            reading,
            out / reading.folder,
            targets,
            threshold,
            number,
            context.job_id,
            live,
        )
        log.write(step=MEASURING)
        measured = measure_reference(
            MeasureReading(
                labels,
                project_dir,
                project_id,
                annotation_type,
                images.load(project_id),
                out / reading.folder,
                reading.classes,
                {**dict.fromkeys(reading.classes, reading.region_threshold), **reading.thresholds},
                reading.nms_iou,
            ),
            reading.output,
            entries,
            groups,
            reading.score_threshold,
        )
        baseline = measure_baseline(
            MeasureReading(
                labels,
                project_dir,
                project_id,
                annotation_type,
                images.load(project_id),
                folder / BASELINE_FOLDER,
                reading.classes,
                dict.fromkeys(reading.classes, DEFAULT_REGION_THRESHOLD),
                reading.nms_iou,
            ),
            reading.output,
            trained_on,
            entries,
            groups,
        )
    except AppError as error:
        log.write(state="failed", finished=now_iso(), error=error.code)
        raise
    log.write(step=WRITING)
    target = version_dir(project_dir, number) / WEIGHTS_FOLDER
    files: list[Path] = []
    if source is None:
        shutil.move(str(out / WEIGHTS_FOLDER), str(target))
        files = sorted(path for path in target.rglob("*") if path.is_file())
    write_answers(project_dir, number, answers)
    if WRITES_ORDER and reading.output == "region_probs" and reading.provides_scores:
        ordered = region_order(out / reading.folder, targets, reading.classes, entries, groups)
        write_order(project_dir, number, ordered)
    levels = level_counts(answers, entries)
    counts = support.counts()
    predict_seconds = float(result.get("predict_seconds") or 0.0)
    own_licences, research_only = licences_of(family)
    inherited = (
        {}
        if source is None
        else {
            "source": source.pointer(),
            "licences": list(dict.fromkeys([*own_licences, *source.licences])),
            "research_only": research_only or source.research_only,
        }
    )
    card: JsonObject = {
        "type": annotation_type,
        "family": family.id,
        "family_version": family.version,
        "approach": family.approach,
        "output": reading.output,
        "provides_scores": reading.provides_scores,
        "created": now_iso(),
        "job": context.job_id,
        "variant": choice.variant["id"],
        "params": choice.params,
        "classes": support.classes,
        "counts": {key: counts[key] for key in ("classes", "support_images", "instances")},
        "support": {
            "n": counts["support_images"],
            "per_class": counts["per_class"],
            "left_out": support.left_out,
            "fingerprint": data_fingerprint(family.id, str(choice.variant["id"]), main),
        },
        "split": split.describe(main, groups),
        "levels": {"likely_from": finite_or_none(threshold), "likely": calibration, "rule": LEVEL_RULE},
        "suggested": {
            "n": reviewable_images(answers, entries),
            "masks": sum(levels.values()),
            **levels,
        },
        "measure": measured.summary,
        **({} if baseline is None else {"baseline": baseline_summary(baseline.summary)}),
        "artefact": {
            "kind": family.artefact,
            "files": [path.relative_to(target.parent).as_posix() for path in files],
            "bytes": sum(path.stat().st_size for path in files),
        },
        "env": {"device": choice.device, "python": outcome.hello.get("python")},
        "timing": {
            "fit_s": result.get("train_seconds"),
            "predict_ms_per_image": round(1000.0 * predict_seconds / max(1, len(answers)), 2),
            "device": choice.device,
            "seconds": round(time.monotonic() - started, 2),
        },
        "warnings": len(outcome.warnings),
        **inherited,
    }
    write_card(project_dir, number, card, list(by_image))
    write_views(project_dir, number, measured.images, measured.maps)
    write_matches(project_dir, number, measured.matches)
    shutil.rmtree(folder, ignore_errors=True)
    log.write(state="done", finished=now_iso(), model=number)
    return {
        "cancelled": False,
        "model": number,
        "type": annotation_type,
        "family": family.id,
        "variant": choice.variant["id"],
        "output": reading.output,
        "counts": card["counts"],
        "measure": measured.summary,
        "levels": levels,
        "seconds": card["timing"]["seconds"],
    }


def submit_train(
    scheduler: Scheduler,
    images: Images,
    labels: Labels,
    families: Families,
    devices: DeviceProbe,
    project_id: str,
    annotation_type: str = SEGMENTATION,
    family_id: str = "",
    variant_id: str | None = None,
    device: str = AUTO,
    params: dict[str, Any] | None = None,
    limits: Limits | None = None,
    consent: bool = False,
    origin: str = TRAIN_ORIGIN,
) -> Job:
    """Queue a segmentation training of a project type on the lane of its device.

    Args:
        scheduler: the job queue.
        images: the image store.
        labels: the label store.
        families: the family catalogue.
        devices: the device probe.
        project_id: the project.
        annotation_type: the annotation type (its label must be a set of polygons and masks).
        family_id: the family (a segmenter that trains in a worker).
        variant_id: the variant, or None for the default of the device.
        device: ``auto`` or a device id.
        params: parameter values; the defaults of the device fill the rest.
        limits: the watchdog times; None uses the defaults.
        consent: whether the person agreed to download the weights of the components of the variant.
        origin: ``train`` (a person asked, the default) or ``auto``.

    Returns:
        The queued ``ml_train`` job.

    Raises:
        ProjectNotFound: if the project does not exist.
        TypeNotFound: if the project does not have the annotation type.
        TypeNotAvailable: if the label of the annotation type is not a set of polygons and masks.
        FamilyNotTrainable: if the family is not a segmenter that trains in a worker.
        NotEnoughExamples: if no class has ``needs.min_per_class`` objects.
        DetectionVersionMissing: if the family derives from a detection version and the project has no current
            one.
        DetectionClassesMissing: if no class of the type shares its name with a class of that version.
        WeightsConsentRequired: if the weights of a component must be downloaded and ``consent`` is false.
    """
    require_type(images.projects.get(project_id), annotation_type)
    ensure_shape_type(annotation_type)
    choice = choose(families, devices, family_id, variant_id, device, params or {}, None, is_segmenter)
    source = read_source(images, project_id, annotation_type) if derives(choice.family) else None
    mask_support(labels, project_id, annotation_type, choice.family, source)
    require_consent_all(scheduler.workspace.root, choice.parts, consent)
    run = partial(
        run_train,
        images,
        labels,
        devices.python,
        project_id,
        annotation_type,
        choice,
        limits,
        consent=consent,
        origin=origin,
    )
    job_params = {
        "type": annotation_type,
        "family": choice.family.id,
        "variant": choice.variant["id"],
        "device": choice.device,
    }
    if origin != TRAIN_ORIGIN:
        job_params["origin"] = origin
    return scheduler.submit(TRAIN, run, project_id, job_params, lane=choice.device)


def run_predict(
    images: Images,
    labels: Labels,
    python: Path,
    project_id: str,
    annotation_type: str,
    choice: DetectChoice,
    card: JsonObject,
    limits: Limits | None,
    context: JobContext,
) -> JsonObject:
    """Run the current segmentation version on the images nobody labelled (the function the scheduler calls).

    Args:
        images: the image store.
        labels: the label store.
        python: the ML Python.
        project_id: the project.
        annotation_type: the annotation type of polygons and masks.
        choice: the family, variant, device and parameters of the version.
        card: the card of the version.
        limits: the watchdog times.
        context: the job context.

    Returns:
        ``{cancelled, model, predicted, suggested, levels, current}``; ``suggested`` is 0 when another version
        became current meanwhile.

    Raises:
        WorkerProtocol: if the worker wrote a file the core refuses.
    """
    project_dir = images.projects.path_of(project_id)
    number = int(card["number"])
    classes = [str(name) for name in card["classes"]]
    reading = reading_of(choice, classes)
    root = images.projects.workspace.root
    folder = run_dir(root, context.job_id)
    entries = open_entries(labels, project_id, annotation_type)
    targets = to_suggest(entries)
    inputs: JsonObject = {
        "classes": classes,
        **version_inputs(images, project_id, annotation_type, choice.family, card, folder),
        "predict": items_of(images, project_id, targets),
    }
    component = component_specs(root, choice, False, context)
    cache = patch_cache_folder(root, choice.params, component.get(DINO_ROLE) or {})
    if cache is not None:
        inputs["cache"] = str(cache)
    spec = worker_spec(
        context.job_id,
        choice.family,
        str(choice.variant["id"]),
        choice.device,
        "predict",
        choice.params,
        component,
        inputs,
    )
    outcome = run_worker(python, spec, folder, context, limits)
    if cache is not None:
        enforce_ceiling(root, read_support(project_dir, number) or [])
    if outcome.cancelled:
        shutil.rmtree(folder, ignore_errors=True)
        return {"cancelled": True, "model": number}
    threshold = card.get("levels", {}).get("likely_from")
    live = writes_suggestions(project_dir, annotation_type, number)
    try:
        answers = write_answers_and_suggestions(
            images,
            labels,
            project_id,
            annotation_type,
            reading,
            folder / "out" / reading.folder,
            targets,
            float("inf") if threshold is None else float(threshold),
            number,
            context.job_id,
            live,
        )
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    return {
        "cancelled": False,
        "model": number,
        "predicted": len(answers),
        "suggested": len(answers) if live else 0,
        "levels": level_counts(answers, entries),
        "current": live,
    }


def submit_predict(
    scheduler: Scheduler,
    images: Images,
    labels: Labels,
    families: Families,
    devices: DeviceProbe,
    project_id: str,
    annotation_type: str = SEGMENTATION,
    model: int | None = None,
    device: str = AUTO,
    limits: Limits | None = None,
) -> Job:
    """Queue the prediction of the current segmentation version: suggestions for the images nobody labelled.

    Args:
        scheduler: the job queue.
        images: the image store.
        labels: the label store.
        families: the family catalogue.
        devices: the device probe.
        project_id: the project.
        annotation_type: the annotation type of polygons and masks.
        model: the version (it must be the current one); None takes the current one.
        device: ``auto`` or a device id.
        limits: the watchdog times.

    Returns:
        The queued ``ml_predict`` job.

    Raises:
        ProjectNotFound: if the project does not exist.
        TypeNotFound: if the project does not have the annotation type.
        TypeNotAvailable: if the label of the annotation type is not a set of polygons and masks.
        ModelNotCurrent: if no version is current or another one is.
        ModelNotFound: if the version does not exist.
        ModelNotPredictable: if the version was not made by a segmenter that predicts in a worker.
        FamilyNotFound: if its family is no longer in the catalogue.
    """
    require_type(images.projects.get(project_id), annotation_type)
    ensure_shape_type(annotation_type)
    project_dir = images.projects.path_of(project_id)
    current = read_current(project_dir, annotation_type)
    number = current if model is None else model
    if number is None or number != current:
        raise ModelNotCurrent(0 if number is None else number, current)
    card = version_card(project_dir, annotation_type, number)
    family = families.get(str(card["family"]))
    if not is_segmenter(family) or not predictable(family, card):
        raise ModelNotPredictable(number)
    probe = devices.get()
    resolved = resolve_device(device, probe, runnable_kinds(family))
    check_ready(family, probe, resolved)
    variant = next(
        (item for item in family.variants if item["id"] == card["variant"]), {"id": card["variant"]}
    )
    choice = DetectChoice(family, variant, resolved, dict(card["params"]))
    run = partial(
        run_predict, images, labels, devices.python, project_id, annotation_type, choice, card, limits
    )
    params = {"type": annotation_type, "model": number, "family": family.id, "device": resolved}
    return scheduler.submit(PREDICT, run, project_id, params, lane=resolved)


def run_measure(
    images: Images,
    labels: Labels,
    python: Path,
    project_id: str,
    annotation_type: str,
    choice: DetectChoice,
    card: JsonObject,
    limits: Limits | None,
    context: JobContext,
) -> JsonObject:
    """Measure a segmentation version again on its reference images now (the function the scheduler calls).

    The version predicts on the images still in the evaluation (some left it since it was made, some came),
    the measure and the views of the Measure tab are made as in the training and replace the ones kept with
    the version. No label, suggestion or answer changes.

    Args:
        images: the image store.
        labels: the label store.
        python: the ML Python.
        project_id: the project.
        annotation_type: the annotation type of polygons and masks.
        choice: the family, variant, device and parameters of the version.
        card: the card of the version.
        limits: the watchdog times.
        context: the job context.

    Returns:
        ``{cancelled, model, measure}``.

    Raises:
        WorkerProtocol: if the worker wrote a file the core refuses.
    """
    project_dir = images.projects.path_of(project_id)
    number = int(card["number"])
    classes = [str(name) for name in card["classes"]]
    reading = reading_of(choice, classes)
    root = images.projects.workspace.root
    folder = run_dir(root, context.job_id)
    entries = open_entries(labels, project_id, annotation_type)
    inputs: JsonObject = {
        "classes": classes,
        **version_inputs(images, project_id, annotation_type, choice.family, card, folder),
        "predict": items_of(images, project_id, reference_images(entries)),
    }
    component = component_specs(root, choice, False, context)
    cache = patch_cache_folder(root, choice.params, component.get(DINO_ROLE) or {})
    if cache is not None:
        inputs["cache"] = str(cache)
    spec = worker_spec(
        context.job_id,
        choice.family,
        str(choice.variant["id"]),
        choice.device,
        "predict",
        choice.params,
        component,
        inputs,
    )
    try:
        outcome = run_worker(python, spec, folder, context, limits)
        if cache is not None:
            enforce_ceiling(root, read_support(project_dir, number) or [])
        if outcome.cancelled:
            return {"cancelled": True, "model": number}
        found_groups = load_groups(project_dir)
        measured = measure_reference(
            MeasureReading(
                labels,
                project_dir,
                project_id,
                annotation_type,
                images.load(project_id),
                folder / "out" / reading.folder,
                reading.classes,
                {**dict.fromkeys(reading.classes, reading.region_threshold), **reading.thresholds},
                reading.nms_iou,
            ),
            reading.output,
            entries,
            {} if found_groups is None else found_groups.by_image,
            reading.score_threshold,
        )
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    write_views(project_dir, number, measured.images, measured.maps)
    write_matches(project_dir, number, measured.matches)
    write_measure(project_dir, number, measured.summary, now_iso())
    return {"cancelled": False, "model": number, "measure": measured.summary}


def submit_measure(
    scheduler: Scheduler,
    images: Images,
    labels: Labels,
    families: Families,
    devices: DeviceProbe,
    project_id: str,
    annotation_type: str,
    model: int,
    device: str = AUTO,
    limits: Limits | None = None,
) -> Job:
    """Queue "Measure again" of a segmentation version: a new prediction on the reference images it has now.

    Args:
        scheduler: the job queue.
        images: the image store.
        labels: the label store.
        families: the family catalogue.
        devices: the device probe.
        project_id: the project.
        annotation_type: the annotation type of polygons and masks.
        model: the version (any, not only the current one).
        device: ``auto`` or a device id.
        limits: the watchdog times.

    Returns:
        The queued ``ml_measure`` job.

    Raises:
        ProjectNotFound: if the project does not exist.
        TypeNotFound: if the project does not have the annotation type.
        TypeNotAvailable: if the label of the annotation type is not a set of polygons and masks.
        ModelNotFound: if the version does not exist.
        ModelNotPredictable: if the version was not made by a segmenter that predicts in a worker.
        FamilyNotFound: if its family is no longer in the catalogue.
    """
    require_type(images.projects.get(project_id), annotation_type)
    ensure_shape_type(annotation_type)
    card = version_card(images.projects.path_of(project_id), annotation_type, model)
    family = families.get(str(card["family"]))
    if not is_segmenter(family) or not predictable(family, card):
        raise ModelNotPredictable(model)
    probe = devices.get()
    resolved = resolve_device(device, probe, runnable_kinds(family))
    check_ready(family, probe, resolved)
    variant = next(
        (item for item in family.variants if item["id"] == card["variant"]), {"id": card["variant"]}
    )
    choice = DetectChoice(family, variant, resolved, dict(card["params"]))
    run = partial(
        run_measure, images, labels, devices.python, project_id, annotation_type, choice, card, limits
    )
    params = {"type": annotation_type, "model": model, "family": family.id, "device": resolved}
    return scheduler.submit(MEASURE, run, project_id, params, lane=resolved)
