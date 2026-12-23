"""What a segmentation learning reads and writes: its inputs, its state, the outcomes and the suggestions."""

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from continuous_learning.core.errors_ml import NotEnoughExamples
from continuous_learning.core.storage import JsonObject
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.classes.filters import ensure_shape_type
from continuous_learning.labeling.classes.label_index import LabelEntry
from continuous_learning.labeling.labels import Labels
from continuous_learning.labeling.shapes.geometry import Mask
from continuous_learning.labeling.shapes.mask_parts import kept_parts
from continuous_learning.labeling.shapes.mask_review import KIND_MASK, KIND_REGION, MaskGuess
from continuous_learning.ml.catalog.components import Components, variant_parts
from continuous_learning.ml.catalog.families import Family
from continuous_learning.ml.core.train_run import TrainRun
from continuous_learning.ml.detection.box_data import (
    BoxSupport,
)
from continuous_learning.ml.detection.box_levels import (
    level_of,
)
from continuous_learning.ml.detection.box_matching import MAX_DETECTIONS
from continuous_learning.ml.detection.choice import (
    DetectChoice,
    require_consent_to_run,
)
from continuous_learning.ml.embeddings.heads import UNCERTAIN
from continuous_learning.ml.learning.state import OBJECTS_UNIT, LearnState
from continuous_learning.ml.segmentation.derived import (
    BOXES_FILE,
    Source,
    derives,
    read_source,
    source_ready,
    write_boxes,
)
from continuous_learning.ml.segmentation.mask_data import (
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
from continuous_learning.ml.segmentation.measure import Reading as MeasureReading
from continuous_learning.ml.segmentation.measure import (
    SegmentMeasure,
    choose_reference,
    measure_reference,
)
from continuous_learning.ml.segmentation.region_baseline import position_prior, write_prior
from continuous_learning.ml.versions.models import (
    list_cards,
    version_dir,
)
from continuous_learning.projects.project_models import SEGMENTATION

OUTPUTS: dict[str, tuple[str, str]] = {  # what a family produces -> (kind of suggestion, folder of files)
    "instance_masks": (KIND_MASK, INSTANCES_FOLDER),
    "region_probs": (KIND_REGION, REGIONS_FOLDER),
}


VALIDATION = "validation."  # the prefix of the folder of the predictions on the validation images


SUPPORT = "support."  # the prefix of the folder of the support images scored leaving each image out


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
# (docs/models/segmentation.md). The same holds for the order from the cached regions of a family by example
# (farthest first, as ml/detection/box_order.py): it is the k-center arm of that replay.
WRITES_ORDER = False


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


def version_choice(
    root: Path, family: Family, card: JsonObject, device: str, components: Components | None = None
) -> DetectChoice:
    """Rebuild the choice of a version to predict with it: its variant with the networks it names.

    Args:
        root: the workspace.
        family: the family of the version.
        card: the card of the version.
        device: the resolved device.
        components: the component catalogue; None reads the in-tree one.

    Returns:
        The family, variant, device, parameters and components (backbone, segmenter) of the version.

    Raises:
        WeightsConsentRequired: if the weights of a component of the version are no longer downloaded.
    """
    variant = next(
        (item for item in family.variants if item["id"] == card["variant"]), {"id": card["variant"]}
    )
    parts = variant_parts(components or Components(), variant) if family.components else ()
    require_consent_to_run(root, family, parts)
    return DetectChoice(family, variant, device, dict(card["params"]), parts)


def segment_learn_state(images: Images, labels: Labels, project_id: str, annotation_type: str) -> LearnState:
    """Say whether a segmentation type can learn: its objects per class and how far it is from its version.

    A class is ready with one object (the least of any segmentation family: each family asks for more with
    ``needs.min_per_class``, which the picker checks); one ready class is enough to learn. The counts come
    from the label index (``Labels.object_support``), so no label file is read.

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
    ensure_shape_type(annotation_type)
    support, counts = labels.object_support(project_id, annotation_type)
    project = images.projects.get(project_id)
    per_class = {item.id: counts.get(item.id, 0) for item in project.classes_of(annotation_type)}
    ready = sum(1 for count in per_class.values() if count > 0)
    cards = list_cards(images.projects.path_of(project_id), annotation_type)
    last = cards[-1] if cards else None
    learned = 0 if last is None else int(last["support"]["n"])
    return LearnState(
        support=support,
        per_class=per_class,
        classes_ready=ready,
        can_learn=ready >= MIN_CLASSES,
        latest=None if last is None else int(last["number"]),
        new_since_last=0 if last is None else max(0, support - learned),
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


def part_score(part: Mask, plane: NDArray[np.float64]) -> float:
    """Give the mean probability of a class under the pixels of one part of its region.

    Args:
        part: ``(height, width)`` booleans, the size of the image, with at least one pixel set.
        plane: the probabilities of the class on the grid of cells of the model.

    Returns:
        The mean of the cells read at the centres of the pixels of the part.
    """
    rows, columns = np.nonzero(part)
    height, width = part.shape
    cells_height, cells_width = plane.shape
    return float(
        plane[
            (2 * rows + 1) * cells_height // (2 * height), (2 * columns + 1) * cells_width // (2 * width)
        ].mean()
    )


def guesses_of(
    path: Path, reading: Reading, size: tuple[int, int], threshold: float, *, split: bool = False
) -> list[MaskGuess]:
    """Read the file of an image and turn it into guesses with their level.

    Args:
        path: the ``.npz`` file of the image.
        reading: the output and thresholds of the job.
        size: the width and height of the image in pixels.
        threshold: the score from which a guess is Likely (infinity for none).
        split: True to give one guess per connected part of each mask (``kept_parts``, specks left out), as
            the suggestions show them: a part of an object keeps its score, a part of a region gets the mean
            probability under its own pixels.

    Returns:
        For objects, the masks after the score threshold and the NMS, best first; for regions, the pixels of
        each class that has some, with the mean probability of its cells as the score.

    Raises:
        WorkerProtocol: if the file breaks the format.
    """
    if reading.output == "instance_masks":
        masks = read_instances(path, reading.classes, size, reading.score_threshold)
        return [
            MaskGuess(item.class_id, part, item.score, level_of(item.score, threshold))
            for item in suppress_masks(masks, reading.nms_iou)
            for part in (kept_parts(item.mask) if split else [item.mask])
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
        whole = float(plane[inside].mean() if inside.any() else plane.max())
        for part in kept_parts(mask) if split else [mask]:
            score = part_score(part, plane) if split else whole
            level = level_of(score, threshold) if reading.provides_scores else UNCERTAIN
            found.append(MaskGuess(class_id, part, score, level))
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
    asked: Collection[str] | None = None,
) -> dict[str, JsonObject]:
    """Read the predictions one image at a time, write them as suggestions (live) and give their summaries.

    Args:
        images: the image store.
        labels: the label store.
        project_id: the project.
        annotation_type: the annotation type of polygons and masks.
        reading: the output and thresholds of the job.
        folder: the folder of the predictions.
        ids: the images to suggest for.
        threshold: the score from which a guess is Likely.
        number: the version.
        run: the job that predicted.
        live: True when the version may write suggestions.
        asked: every image the worker was asked to predict (``ids`` and the images to check), or None when
            it was asked for ``ids`` only.

    Returns:
        Image id to the summary of its answer (``summary_of``).

    Raises:
        WorkerProtocol: if a file breaks the format.
    """
    records = images.active(project_id)
    present = check_files(folder, ids if asked is None else asked)
    answers: dict[str, JsonObject] = {}
    for image_id in ids:
        record = records.get(image_id)
        if image_id not in present or record is None:
            continue
        guesses = guesses_of(
            folder / f"{image_id}.npz", reading, (record.width, record.height), threshold, split=True
        )
        answers[image_id] = summary_of(guesses, number, run)
        if live:
            labels.suggest_masks_many(
                project_id,
                [(image_id, guesses, number, run)],
                kind=reading.kind,
                annotation_type=annotation_type,
            )
    return answers


def measure_baseline(
    reading: MeasureReading,
    output: str,
    lines: Sequence[JsonObject],
    entries: Mapping[str, LabelEntry | None],
    groups: Mapping[str, str],
    examples: Collection[str],
) -> SegmentMeasure | None:
    """Measure the position prior of the support on the reference, for context on the card of regions.

    The prior is written only for the images the measure uses (``choose_reference``): the same images and
    numbers as writing it for every reference image and picking the subset afterwards.

    Args:
        reading: how to read the files (its ``folder`` gets the files of the prior) and the reference.
        output: the output of the version; only ``region_probs`` has a baseline.
        lines: the dataset view the version learned from.
        entries: image id to label index entry.
        groups: image id to near-duplicate group.
        examples: the images the version learned from (the measure leaves out the ones nearly the same).

    Returns:
        The measure of the prior, or None for a version of objects.
    """
    if output != "region_probs":
        return None
    prior = position_prior(lines, list(reading.classes))
    subset = choose_reference(reading, entries, examples, groups)
    write_prior(reading.folder, subset.ids, reading.classes, prior)
    return measure_reference(reading, output, entries, groups, 0.0, examples, subset)


@dataclass
class SegmentRun(TrainRun[DetectChoice, BoxSupport]):
    """The state of a segmentation training: what the shared run keeps, and what only masks need.

    Attributes:
        source: the detection version the masks derive from, or None when the family trains.
        reading: how the worker's files are read (output, classes and thresholds).
        cache: the patch cache folder, or None.
        live: whether the version writes the suggestions (no version was made current).
        baseline: the measure of the baseline of regions, or None.
        levels: how many answers are in each level.
        target: the weights folder of the version.
        checks: the images marked as having no object, to check.
        checked: ``{images, found}`` of those checks.
    """

    source: Source | None = field(init=False, default=None)
    reading: Reading = field(init=False)
    cache: Path | None = field(init=False, default=None)
    live: bool = field(init=False, default=False)
    baseline: Any = field(init=False, default=None)
    levels: dict[str, int] = field(init=False)
    target: Path = field(init=False)
    checks: list[str] = field(init=False, default_factory=list)
    checked: JsonObject = field(init=False, default_factory=dict)
