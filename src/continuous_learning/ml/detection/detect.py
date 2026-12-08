"""Detection jobs: ``ml_train`` makes a version of an annotation type of boxes, ``ml_predict`` refreshes it.

A detection family (``produces: boxes``, docs/models/README.md 2.3) runs in the ML Python on the lane of its
device; the server prepares the data, follows the protocol and keeps the results. NumPy only here.

**Train** (``submit_train``, then ``run_train``):

1. **Data**: the dataset view of the type (``Labels.box_dataset``: the boxes a person drew, corrected or
   confirmed, ``complete`` and ``absent``, of the images marked complete only: an In progress image is left
   out; never a reference box or a guess), restricted to the classes with at least ``needs.min_per_class``
   boxes (``ml/detection/box_data.py``). Each version learns from all of it (full replay).
2. **Split**: training and validation by the main class of each image and by near-duplicate group
   (``ml/split.py``), with the seed of the parameters. The training images go to the worker as
   ``dataset.jsonl``; the validation images only as images, their boxes stay in the server, except for a
   family that trains (``approach: finetune``), which gets them as ``validation.jsonl`` to pick its best
   epoch (the levels are calibrated on the same images, as in classification; the measure never is).
3. **Worker** ``fit``: learns, then writes ``validation.boxes.jsonl`` and ``boxes.jsonl`` (every image nobody
   labelled in the type, the reference images among them, and the images marked as having no object, to check
   them) and its artefact in ``weights/``.
4. **Boxes**: read and checked by the core (``ml/detection/box_predictions.py``), then the score threshold
and NMS of
   the parameters (``score_threshold``, ``nms_iou``).
5. **Levels**: the score from which a box is *Likely* is calibrated on the validation boxes and, for a
   family by example, on the support boxes it scored leaving each image out (``support.boxes.jsonl``: out of
   sample, like the leave-one-out answers of classification) (``ml/detection/box_levels.py``); every other
   box is *Uncertain*.
6. **Measure**: mAP50 and mAP50-95 on the reference boxes of the images still in the evaluation, with the
   group bootstrap, the floor of reference boxes per class and the frozen subset of
   ``ml/measure/measure_boxes.py`` (the boxes after NMS, before the score threshold; recall and precision at
   the threshold).
7. **Version**: ``models/m<N>/`` gets the artefact, the answers (``answers.json``: the boxes of every image,
   with their level) and the immutable card (family, variant, parameters, counts, levels, measure, timing,
   licences). While no version was made current (the live loop, as in classification) the answers are
   written as suggestions of kind ``box``; once a person made one current (``ml/promote.py``), only that
   version writes them.
8. **Check**: on an image marked as having no object (complete with no box, or a class marked absent with no
   box; ``to_check``) the boxes kept after the score threshold that contradict the mark become suggestions
   with ``check: true`` (``Labels.suggest_checks_many``), under the same rule as the suggestions; the label
   does not change until a person answers them. They are not part of ``answers.json`` and the card only
   counts them (``checked``). An image with boxes and the ``complete`` mark is never predicted again.

**Predict** (``submit_predict``): the current version runs again on the images nobody labelled and writes
their suggestions; a cancel keeps what was there.
"""

import shutil
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import Any

from continuous_learning.core.errors import AppError
from continuous_learning.core.errors_ml import (
    FamilyNotTrainable,
    FamilyParamsInvalid,
    ModelNotCurrent,
    ModelNotFound,
    ModelNotPredictable,
    NotEnoughExamples,
)
from continuous_learning.core.scheduler import Job, JobContext, Scheduler
from continuous_learning.core.storage import JsonObject
from continuous_learning.core.workspace import now_iso
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.boxes.box_review import contradicting
from continuous_learning.labeling.classes.filters import ensure_box_type
from continuous_learning.labeling.classes.label_index import LabelEntry
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.catalog.components import Component, Components, Variant, variant_parts
from continuous_learning.ml.catalog.families import (
    Families,
    Family,
    check_ready,
    resolve_params,
    runnable_kinds,
)
from continuous_learning.ml.catalog.self_check import run_dir
from continuous_learning.ml.catalog.weights import DownloadCancelled, ensure_weights, require_consent_all
from continuous_learning.ml.detection.box_data import (
    VIEW_FILE,
    BoxSupport,
    main_class,
    trainable_boxes,
    view_lines,
    write_view,
)
from continuous_learning.ml.detection.box_errors import errors_page
from continuous_learning.ml.detection.box_levels import (
    LEVEL_RULE,
    calibration_outcomes,
    level_of,
    missing_images,
    score_calibration,
    validation_outcomes,
)
from continuous_learning.ml.detection.box_matching import Detection, ImageBoxes, Reference
from continuous_learning.ml.detection.box_order import box_order
from continuous_learning.ml.detection.box_predictions import (
    BOXES_FILE,
    DEFAULT_NMS_IOU,
    DEFAULT_SCORE_THRESHOLD,
    PredictedBox,
    clean_boxes,
    drop_contained,
    read_boxes,
)
from continuous_learning.ml.detection.derived import Source, is_derived, kind_of_source, open_source
from continuous_learning.ml.detection.derived_anomaly import anomaly_source_inputs
from continuous_learning.ml.detection.finetune import (
    FINETUNE,
    MEASURE,
    PREDICT,
    TRAIN,
    EpochLog,
    data_fingerprint,
    items_of,
    open_entries,
    version_card,
    worker_spec,
)
from continuous_learning.ml.embeddings.heads import LIKELY, LIKELY_OK, UNCERTAIN, finite_or_none
from continuous_learning.ml.envs.devices import AUTO, DeviceProbe, device_kind, resolve_device
from continuous_learning.ml.groups import load_groups
from continuous_learning.ml.learn import BOXES_UNIT, LearnState
from continuous_learning.ml.measure.measure import SEED
from continuous_learning.ml.measure.measure_boxes import (
    REFERENCE,
    SUBSET_CAP,
    evaluation_subset,
    measure_boxes,
)
from continuous_learning.ml.models import (
    list_cards,
    read_support,
    reserve_number,
    version_dir,
    write_card,
    write_measure,
)
from continuous_learning.ml.patch_cache import enforce_ceiling, patch_cache_folder
from continuous_learning.ml.runner import Context, Limits, run_worker
from continuous_learning.ml.sam_cache import DEFAULT_PRECISION, SamCache
from continuous_learning.ml.split import split_support
from continuous_learning.ml.versions import (
    FINETUNE_RUN,
    TRAIN_ORIGIN,
    read_answers,
    read_current,
    write_answers,
    write_order,
    writes_suggestions,
)
from continuous_learning.projects.project_models import DETECTION, require_type

BOXES = "boxes"
BOXES_KIND = "box"
VALIDATION_FILE = "validation.boxes.jsonl"
SUPPORT_FILE = (
    "support.boxes.jsonl"  # a family by example: the support boxes, each image scored without itself
)
WEIGHTS_FOLDER = "weights"
MIN_CLASSES = 1
READING = "reading"  # the steps of a detection training, written in its run log as ``step``
FINDING = "finding"
MEASURING = "measuring"
WRITING = "writing"
STEPS = (READING, FINDING, MEASURING, WRITING)
TUNED = "auto"  # a parameter left to the family, which tunes it on the support and reports it as ``tuned``
MATCHING_CACHE = Path("cache") / "matching"
SEGMENTER = "segmenter"
DETECTOR = "detector"
MATCHING = "matching"  # the approach of a family that finds by example
SAM_ROLE = "sam"
DINO_ROLE = "dino"
DETECTOR_ROLE = "detector"
VALIDATION_VIEW = "validation.jsonl"  # a family that trains: the boxes of the validation images
DENSE_SIZE = 448  # the DINOv2 input of a matching family: a 32 x 32 grid of patch tokens


@dataclass(frozen=True)
class DetectChoice:
    """What a detection training runs: the family, its variant, the device and the parameters.

    Attributes:
        family: the family.
        variant: the variant of the manifest.
        device: the resolved device.
        params: the resolved parameters.
    """

    family: Family
    variant: dict[str, Any]
    device: str
    params: dict[str, Any]
    parts: tuple[tuple[Component, Variant], ...] = ()
    tuned: Mapping[str, Any] = field(default_factory=dict)
    source: Source | None = None

    def value(self, name: str, default: float) -> float:
        """Give a numeric parameter of the core, the value the family tuned when it was left at ``auto``.

        Args:
            name: ``score_threshold`` or ``nms_iou``.
            default: the default of the core.

        Returns:
            The parameter, the tuned value for ``auto`` (the default before the family reported one).
        """
        given = self.params.get(name, default)
        if given == TUNED:
            return float(self.tuned.get(name, default))
        return float(given)

    @property
    def score_threshold(self) -> float:
        """Give the least score of a suggested box.

        Returns:
            The ``score_threshold`` parameter (tuned when ``auto``), or the default of the core.
        """
        return self.value("score_threshold", DEFAULT_SCORE_THRESHOLD)

    @property
    def nms_iou(self) -> float:
        """Give the IoU of the non-maximum suppression.

        Returns:
            The ``nms_iou`` parameter (tuned when ``auto``), or the default of the core.
        """
        return self.value("nms_iou", DEFAULT_NMS_IOU)


def is_detector(family: Family) -> bool:
    """Tell whether a family trains a detector the core can follow.

    Args:
        family: the family.

    Returns:
        True when it predicts boxes, learns from boxes and runs ``fit`` and ``predict`` in a worker.
    """
    operations = family.operations
    return (
        BOXES in family.produces
        and BOXES in family.needs.get("data", [])
        and operations.get("fit", {}).get("where") == "worker"
        and operations.get("predict", {}).get("where") == "worker"
    )


def choose(
    families: Families,
    devices: DeviceProbe,
    family_id: str,
    variant_id: str | None,
    device: str,
    params: dict[str, Any],
    components: Components | None = None,
    trainable: Callable[[Family], bool] = is_detector,
) -> DetectChoice:
    """Resolve the family, variant, device and parameters of a detection training.

    Args:
        families: the family catalogue.
        devices: the device probe.
        family_id: the family.
        variant_id: the variant, or None for the default of the device kind.
        device: ``auto`` or a device id.
        params: the parameter values given.
        components: the component catalogue (the networks a variant names in ``component_variants``); None
            reads the in-tree one.
        trainable: tells whether the core can follow a family (a detector by default; ``ml/segment.py`` gives
            the one of the segmentation families).

    Returns:
        The choice.

    Raises:
        FamilyNotFound: if the family does not exist.
        FamilyNotTrainable: if ``trainable`` refuses it (by default: not a detector that trains in a worker).
        DeviceUnavailable: if the device was not detected.
        MlPythonUnavailable: if the ML Python does not answer.
        FamilyNotInstalled: if a module is missing.
        FamilyDeviceNotSupported: if the family does not run on the device.
        FamilyParamsInvalid: if a parameter or the variant is not allowed.
        ComponentNotFound: if a component the variant names is not in the catalogue.
    """
    family = families.get(family_id)
    if not trainable(family):
        raise FamilyNotTrainable(family.id)
    probe = devices.get()
    resolved = resolve_device(device, probe, runnable_kinds(family))
    check_ready(family, probe, resolved)
    kind = device_kind(resolved)
    values = resolve_params(family, params, kind)
    if variant_id is None:
        variant = next((item for item in family.variants if kind in item.get("default_for", [])), None)
        variant = variant or family.variants[0]
    else:
        variant = next((item for item in family.variants if item["id"] == variant_id), {})
        if not variant:
            raise FamilyParamsInvalid(family.id, "variant")
    parts = variant_parts(components or Components(), variant) if family.components else ()
    return DetectChoice(family, variant, resolved, values, parts)


def component_specs(root: Path, choice: DetectChoice, consent: bool, context: Context) -> JsonObject:
    """Make the networks of a variant that names components ready and describe them for the worker.

    Args:
        root: the workspace.
        choice: the training choice (its ``parts``).
        consent: whether the person agreed to download the weights.
        context: the job or bench context (progress and cancel of the downloads).

    Returns:
        ``{sam: {...}, dino: {...}}`` (one entry per component, keyed by its role: ``sam`` for the segmenter,
        ``dino`` for the backbone, ``detector`` for a detector) with the model, input size, preprocessing and
        the cached weights file (a detector also gets ``config``, its architecture, and its own input size);
        empty for a family without components.

    Raises:
        WeightsConsentRequired: if a download is needed without consent.
        DownloadCancelled: if the job was cancelled during a download.
    """
    specs: JsonObject = {}
    for component, variant in choice.parts:
        weights = ensure_weights(root, component, variant, consent, context.progress, context.cancelled)
        preprocessing = component.preprocessing
        segmenter = component.kind == SEGMENTER
        spec: JsonObject = {
            "id": component.id,
            "variant": variant.id,
            "model": variant.model,
            "size": int(preprocessing["size"]) if segmenter else DENSE_SIZE,
            "mean": preprocessing["mean"],
            "std": preprocessing["std"],
            "interpolation": preprocessing["interpolation"],
            "weights": None if weights is None else str(weights),
        }
        if component.kind == DETECTOR:
            config = component.variant_config(variant)
            spec["size"] = int(config.pop("resolution", preprocessing["size"]))
            spec["config"] = config
            specs[DETECTOR_ROLE] = spec
        else:
            specs[SAM_ROLE if segmenter else DINO_ROLE] = spec
    return specs


def cache_inputs(root: Path, choice: DetectChoice) -> JsonObject:
    """Give a matching worker its cache folders: the regions per image and the SAM embeddings of the support.

    The regions folder is named after everything that changes them (SAM variant, points per side, DINOv2
    variant and input size; for a detector that matches by example, its variant and input size), so another
    choice never reads them.

    Args:
        root: the workspace.
        choice: the training choice.

    Returns:
        ``{cache, sam_cache}`` for a family with a segmenter, ``{cache}`` for a detector that matches by
        example (OWLv2); empty for the others.
    """
    roles = {component.kind: (component, variant) for component, variant in choice.parts}
    if SEGMENTER not in roles:
        if choice.family.approach != MATCHING or DETECTOR not in roles:
            return {}
        detector, detector_variant = roles[DETECTOR]
        config = detector.variant_config(detector_variant)
        size = int(config.get("resolution", detector.preprocessing["size"]))
        return {"cache": str(root / MATCHING_CACHE / f"{detector.id}-{detector_variant.id}-{size}")}
    sam, sam_variant = roles[SEGMENTER]
    names = [f"{sam.id}-{sam_variant.id}", f"p{int(choice.params.get('points_per_side', 32))}"]
    names += [
        f"{component.id}-{variant.id}-{DENSE_SIZE}"
        for component, variant in choice.parts
        if component.kind != SEGMENTER
    ]
    cache = SamCache(root, sam.id, sam_variant.id, DEFAULT_PRECISION)
    return {"cache": str(root / MATCHING_CACHE / "_".join(names)), "sam_cache": str(cache.folder)}


def keep_sam_cache(root: Path, choice: DetectChoice, keep: Sequence[str]) -> None:
    """Bring the SAM cache back under its ceiling after a matching job, keeping the support images.

    Args:
        root: the workspace.
        choice: the training choice.
        keep: the image ids whose embeddings stay.
    """
    for component, variant in choice.parts:
        if component.kind == SEGMENTER:
            SamCache(root, component.id, variant.id, DEFAULT_PRECISION).enforce_ceiling(keep)


def attach_source(
    images: Images,
    families: Families,
    devices: DeviceProbe,
    components: Components | None,
    project_id: str,
    annotation_type: str,
    choice: DetectChoice,
    card: JsonObject | None = None,
) -> DetectChoice:
    """Give a family that derives boxes the region version it follows (any other choice stays as it is).

    Args:
        images: the image store.
        families: the family catalogue.
        devices: the device probe.
        components: the component catalogue; None reads the in-tree one.
        project_id: the project.
        annotation_type: the annotation type of boxes.
        choice: the choice.
        card: the card of a version being predicted or measured again: its recorded source is followed; None
            takes the current region version (a new training).

    Returns:
        The choice with its ``source``.

    Raises:
        DerivedSourceMissing: if there is no region version to follow.
        FamilyNotInstalled: if the source family lacks a module.
        FamilyDeviceNotSupported: if the source family does not run on the device.
        WeightsConsentRequired: if the networks of the source are not downloaded.
    """
    if not is_derived(choice.family):
        return choice
    recorded: dict[str, Any] = dict((card or {}).get("source") or {})
    project_dir = images.projects.path_of(project_id)
    kind = kind_of_source(
        project_dir,
        families,
        str(choice.params.get("source", "auto")),
        recorded.get("type") if card is not None else None,
    )
    source = open_source(
        images.projects.get(project_id),
        project_dir,
        families,
        components or Components(),
        annotation_type,
        devices.get(),
        choice.device,
        recorded.get("model") if card is not None else None,
        recorded.get("class_map") if card is not None else None,
        kind,
    )
    require_consent_all(images.projects.workspace.root, source.parts, False)
    return replace(choice, source=source)


def source_inputs(root: Path, choice: DetectChoice, context: JobContext) -> JsonObject:
    """Describe the region version a derived family follows, as the spec of its ``predict``.

    Args:
        root: the workspace.
        choice: the choice (its ``source``).
        context: the job context.

    Returns:
        ``{source, class_map}`` for a family that derives boxes; empty for the others.
    """
    source = choice.source
    if source is None:
        return {}
    if source.scale is not None:
        return anomaly_source_inputs(root, source, choice.device, context)
    spec_choice = DetectChoice(source.family, source.variant, choice.device, source.params, source.parts)
    component = component_specs(root, spec_choice, False, context)
    inputs: JsonObject = {"classes": source.classes, "weights": str(source.weights)}
    cache = patch_cache_folder(root, source.params, component.get(DINO_ROLE) or {})
    if cache is not None:
        inputs["cache"] = str(cache)
    spec = worker_spec(
        context.job_id,
        source.family,
        str(source.variant["id"]),
        choice.device,
        "predict",
        source.params,
        component,
        inputs,
    )
    return {"source": spec, "class_map": source.class_map}


def keep_source_cache(root: Path, project_dir: Path, choice: DetectChoice) -> None:
    """Bring the patch cache of the region version back under its ceiling after a derived job.

    Args:
        root: the workspace.
        project_dir: the project folder.
        choice: the choice (its ``source``).
    """
    if choice.source is not None and choice.source.params.get("keep_patches"):
        enforce_ceiling(root, read_support(project_dir, choice.source.number) or [])


def box_support(labels: Labels, project_id: str, annotation_type: str, family: Family) -> BoxSupport:
    """Read the examples a detection family learns from, refusing too few.

    Args:
        labels: the label store.
        project_id: the project.
        annotation_type: the annotation type of boxes.
        family: the family (its ``needs.min_per_class``).

    Returns:
        The examples of the classes with enough boxes.

    Raises:
        NotEnoughExamples: if no class has ``needs.min_per_class`` boxes.
    """
    minimum = int(family.needs.get("min_per_class", 1))
    support = trainable_boxes(labels.box_dataset(project_id, annotation_type=annotation_type), minimum)
    if len(support.classes) < MIN_CLASSES:
        raise NotEnoughExamples(len(support.classes), MIN_CLASSES, minimum)
    return support


def box_learn_state(images: Images, labels: Labels, project_id: str, annotation_type: str) -> LearnState:
    """Say whether a type of boxes can learn: its boxes per class and how far it is from its last version.

    A class is ready with one box (the least of any detection family: each family asks for more with
    ``needs.min_per_class``, which the picker checks); one ready class is enough to learn.

    Args:
        images: the image store (it knows the project folder).
        labels: the label store.
        project_id: the project.
        annotation_type: the annotation type of boxes.

    Returns:
        The state, with ``unit`` ``boxes``: ``per_class`` counts the boxes of the support and ``support`` its
        images.

    Raises:
        ProjectNotFound: if the project does not exist.
        TypeNotFound: if the project does not have the annotation type.
        TypeNotAvailable: if the label of the annotation type is not a set of boxes.
    """
    view = labels.box_dataset(project_id, annotation_type=annotation_type)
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
        unit=BOXES_UNIT,
        min_classes=MIN_CLASSES,
    )


def to_suggest(entries: Mapping[str, LabelEntry | None]) -> list[str]:
    """List the images nobody labelled in the type (the reference images among them).

    Args:
        entries: image id to label index entry.

    Returns:
        Their ids.
    """
    return [image_id for image_id, entry in entries.items() if entry is None or not entry.labeled]


def to_check(entries: Mapping[str, LabelEntry | None]) -> list[str]:
    """List the images a person marked as having no object, which a new version checks.

    Args:
        entries: image id to label index entry.

    Returns:
        The ids of the images with no box that are marked complete or have a class marked absent.
    """
    return [
        image_id
        for image_id, entry in entries.items()
        if entry is not None and not entry.boxes and (entry.complete or bool(entry.absent))
    ]


def found_checks(answers: Mapping[str, JsonObject], entries: Mapping[str, LabelEntry | None]) -> int:
    """Count the images marked as having no object where a version found a box that contradicts the mark.

    Args:
        answers: image id to the answer of the version on the images to check.
        entries: image id to label index entry.

    Returns:
        How many images have at least one such box.
    """
    found = 0
    for image_id, answer in answers.items():
        entry = entries.get(image_id)
        if entry is not None and contradicting(answer["boxes"], entry.complete, entry.absent):
            found += 1
    return found


def predicted(
    folder: Path, name: str, classes: Sequence[str], images: Images, project_id: str, ids: Sequence[str]
) -> dict[str, list[PredictedBox]]:
    """Read a prediction file of the worker, checked against the images it was asked for.

    Args:
        folder: the output folder.
        name: the file name.
        classes: the class ids of the job.
        images: the image store.
        project_id: the project.
        ids: the images the worker was asked to predict.

    Returns:
        Image id to its boxes (before threshold and NMS).
    """
    records = images.load(project_id)
    sizes = {
        image_id: (records[image_id].width, records[image_id].height)
        for image_id in ids
        if image_id in records
    }
    return read_boxes(folder / name, classes, sizes)


def clean_all(
    boxes: Mapping[str, Sequence[PredictedBox]], choice: DetectChoice
) -> dict[str, list[PredictedBox]]:
    """Apply the score threshold and NMS of a training choice to the boxes of every image.

    Args:
        boxes: image id to its boxes, before threshold and NMS.
        choice: the training choice (its tuned score threshold and NMS IoU).

    Returns:
        Image id to the boxes kept, best first.
    """
    return {
        image_id: clean_boxes(found, choice.score_threshold, choice.nms_iou)
        for image_id, found in boxes.items()
    }


def answers_from(
    boxes: Mapping[str, Sequence[PredictedBox]], choice: DetectChoice, threshold: float, number: int, run: str
) -> dict[str, JsonObject]:
    """Turn predicted boxes into the answers of a version (the shape of the suggestions of an image).

    Args:
        boxes: image id to its boxes after NMS.
        choice: the training choice (its score threshold).
        threshold: the score from which a box is Likely.
        number: the version.
        run: the job that predicted.

    Returns:
        Image id to ``{boxes: [{class, bbox, score, level}], model, run}``; an Uncertain box mostly inside a
        better box of its class is left out (``drop_contained``).
    """
    answers: dict[str, JsonObject] = {}
    for image_id, found in boxes.items():
        kept = drop_contained(clean_boxes(found, choice.score_threshold, choice.nms_iou), threshold)
        answers[image_id] = {
            "boxes": [{**item.to_json(), "level": level_of(item.score, threshold)} for item in kept],
            "model": number,
            "run": run,
        }
    return answers


def level_counts(
    answers: Mapping[str, JsonObject], entries: Mapping[str, LabelEntry | None]
) -> dict[str, int]:
    """Count the suggested boxes per level, the ones a person can review.

    The one rule of the numbers of a version (its card, Runs and a job result): the boxes of the images kept
    to measure are left out, because Label hides them until the person has labelled the image.

    Args:
        answers: image id to answer.
        entries: image id to label index entry.

    Returns:
        ``{likely, uncertain}``.
    """
    levels = Counter(
        str(item["level"])
        for image_id, answer in answers.items()
        if not held_back(entries.get(image_id))
        for item in answer["boxes"]
    )
    return {level: levels.get(level, 0) for level in (LIKELY, UNCERTAIN)}


def held_back(entry: LabelEntry | None) -> bool:
    """Tell whether an image is kept to measure, so its suggested boxes are not shown.

    Args:
        entry: the label index entry of the image, or None.

    Returns:
        True when the image is part of the reference evaluation.
    """
    return entry is not None and entry.in_evaluation


def reviewable_images(answers: Mapping[str, JsonObject], entries: Mapping[str, LabelEntry | None]) -> int:
    """Count the images with at least one suggested box that a person can review.

    Args:
        answers: image id to answer.
        entries: image id to label index entry.

    Returns:
        How many images are not kept to measure and have a box.
    """
    return sum(
        1 for image_id, answer in answers.items() if answer["boxes"] and not held_back(entries.get(image_id))
    )


def measure_reference(
    labels: Labels,
    project_id: str,
    annotation_type: str,
    entries: Mapping[str, LabelEntry | None],
    boxes: Mapping[str, Sequence[PredictedBox]],
    groups: Mapping[str, str],
    score_threshold: float,
) -> JsonObject:
    """Measure the predicted boxes on the reference boxes of the images still in the evaluation.

    Args:
        labels: the label store.
        project_id: the project.
        annotation_type: the annotation type of boxes.
        entries: image id to label index entry.
        boxes: image id to its boxes after NMS, before the score threshold.
        groups: image id to near-duplicate group.
        score_threshold: the score of recall and precision.

    Returns:
        The summary of ``measure_boxes`` with ``without_answer``: reference images the worker did not answer.
    """
    evaluated: list[ImageBoxes] = []
    without = 0
    for image_id, entry in entries.items():
        if entry is None or not entry.in_evaluation or entry.reference is None:
            continue
        if image_id not in boxes:
            without += 1
            continue
        reference = labels.get(project_id, image_id, annotation_type=annotation_type).reference
        truth = (
            []
            if reference is None
            else [Reference(str(item["class"]), item["bbox"]) for item in reference.objects]
        )
        guesses = [Detection(item.class_id, item.bbox, item.score) for item in boxes[image_id]]
        complete = reference is not None and reference.complete
        evaluated.append(ImageBoxes(image_id, truth, guesses, groups.get(image_id), complete))
    summary = measure_boxes(evaluated, REFERENCE, score_threshold).summary
    return {**summary, "without_answer": without}


def reference_boxes(
    labels: Labels,
    project_id: str,
    annotation_type: str,
    answers: Mapping[str, JsonObject],
    groups: Mapping[str, str],
) -> tuple[list[ImageBoxes], dict[str, list[str]]]:
    """Pair the reference boxes of the images still in the evaluation with the answers of a version.

    Args:
        labels: the label store.
        project_id: the project.
        annotation_type: the annotation type of boxes.
        answers: image id to the answer of the version (its boxes at or above the saved score, with level).
        groups: image id to near-duplicate group.

    Returns:
        The frozen subset of the evaluation (the same images the measure used, when they are still there) and,
        per image, the level of each predicted box in order.
    """
    evaluated: list[ImageBoxes] = []
    levels: dict[str, list[str]] = {}
    for image_id, entry in open_entries(labels, project_id, annotation_type).items():
        if entry is None or not entry.in_evaluation or entry.reference is None:
            continue
        reference = labels.get(project_id, image_id, annotation_type=annotation_type).reference
        if reference is None:
            continue
        boxes = list(answers.get(image_id, {}).get("boxes", []))
        truth = [Reference(str(item["class"]), item["bbox"]) for item in reference.objects]
        guesses = [Detection(str(item["class"]), item["bbox"], float(item["score"])) for item in boxes]
        evaluated.append(ImageBoxes(image_id, truth, guesses, groups.get(image_id), reference.complete))
        levels[image_id] = [str(item.get("level", UNCERTAIN)) for item in boxes]
    return evaluation_subset(evaluated, SUBSET_CAP, SEED), levels


def image_errors(
    labels: Labels,
    project_id: str,
    annotation_type: str,
    image_id: str,
    answers: Mapping[str, JsonObject],
    threshold: float,
) -> JsonObject | None:
    """Compare the answer of a version with the boxes a person drew on one image (Label's layer of errors).

    Args:
        labels: the label store.
        project_id: the project.
        annotation_type: the annotation type of boxes.
        image_id: the image.
        answers: image id to the answer of the version.
        threshold: the score from which a box is shown.

    Returns:
        The row of ``errors_page`` (``reference`` holds the boxes of the person);
        None when the version kept no answer for the image, the person drew no box, or the image is still kept
        to measure (it stays blind: its errors are in Evaluate).
    """
    entry = open_entries(labels, project_id, annotation_type).get(image_id)
    if entry is None or entry.in_evaluation or image_id not in answers:
        return None
    label = labels.get(project_id, image_id, annotation_type=annotation_type)
    truth = [
        Reference(str(item["class"]), item["bbox"])
        for item in label.objects
        if item.get("kind") == BOXES_KIND
    ]
    if not truth:
        return None
    boxes = list(answers[image_id].get("boxes", []))
    guesses = [Detection(str(item["class"]), item["bbox"], float(item["score"])) for item in boxes]
    levels = {image_id: [str(item.get("level", UNCERTAIN)) for item in boxes]}
    page = errors_page([ImageBoxes(image_id, truth, guesses, None, label.complete)], levels, threshold)
    return (
        page["images"][0]
        if page["images"]
        else {"image_id": image_id, "reference": [], "model": [], "errors": [], "counts": {}}
    )


def licences_of(family: Family) -> tuple[list[str], bool]:
    """Give the licences a version carries and whether it is for research only.

    Args:
        family: the family.

    Returns:
        The distinct licences of the code and the weights (``none`` left out) and ``research_only``.
    """
    licence = family.licence
    names = [
        str(licence.get(key)) for key in ("code", "weights") if licence.get(key) not in (None, "", "none")
    ]
    return list(dict.fromkeys(names)), bool(licence.get("research_only"))


def warm_start(
    project_dir: Path, annotation_type: str, choice: DetectChoice, classes: list[str]
) -> int | None:
    """Pick the version a training that trains starts from: the current one, when it fits.

    It fits when ``warm_start`` is on and the current version has weights of the same family, variant and
    classes (in the same order); otherwise the training starts from the pretrained weights.

    Args:
        project_dir: the project folder.
        annotation_type: the annotation type of boxes.
        choice: the training choice.
        classes: the classes of the job.

    Returns:
        The number of the version, or None.
    """
    if not choice.params.get("warm_start"):
        return None
    current = read_current(project_dir, annotation_type)
    if current is None:
        return None
    try:
        card = version_card(project_dir, annotation_type, current)
    except ModelNotFound:
        return None
    same = (
        card.get("family") == choice.family.id
        and card.get("variant") == choice.variant["id"]
        and [str(name) for name in card.get("classes") or []] == classes
    )
    return current if same and card.get("artefact", {}).get("files") else None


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
    """Run a detection training (the function the scheduler calls).

    Args:
        images: the image store.
        labels: the label store.
        python: the ML Python.
        project_id: the project.
        annotation_type: the annotation type of boxes.
        choice: the family, variant, device and parameters.
        limits: the watchdog times; None uses the defaults.
        context: the job context.
        consent: whether the person agreed to download the weights of the components.
        origin: ``train`` (a person asked) or ``auto`` (``ml/auto_learn.py``); it goes in the run log.

    Returns:
        ``{cancelled, model, type, family, variant, counts, measure, levels, checked, seconds}``; only
        ``cancelled`` after a cancel. ``checked`` is ``{images, found}``: the images marked as having no
        object that the version looked at, and those where it found a box that contradicts the mark.

    Raises:
        NotEnoughExamples: if no class has enough boxes when the job starts.
    """
    started = time.monotonic()
    root = images.projects.workspace.root
    project_dir = images.projects.path_of(project_id)
    family = choice.family
    support = box_support(labels, project_id, annotation_type, family)
    by_image = {str(line["image_id"]): line for line in support.lines}
    found_groups = load_groups(project_dir)
    groups = {} if found_groups is None else found_groups.by_image
    main = {image_id: main_class(line) for image_id, line in by_image.items()}
    split = split_support(
        main, groups, float(choice.params.get("validation_share", 0.2)), int(choice.params.get("seed", 0))
    )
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
            "support": {"images": len(support.lines), "boxes": int(support.counts()["instances"])},
            "model": None,
            "step": READING,
        },
    )
    log.write()
    folder = run_dir(root, context.job_id)
    trained_on = view_lines(images, project_id, [by_image[i] for i in split.train], groups)
    write_view(folder / VIEW_FILE, trained_on)
    validation = view_lines(images, project_id, [by_image[i] for i in split.validation], groups)
    entries = open_entries(labels, project_id, annotation_type)
    targets = to_suggest(entries)
    checks = to_check(entries)
    inputs: JsonObject = {
        "classes": support.classes,
        "dataset": str(folder / VIEW_FILE),
        "validation": items_of(images, project_id, split.validation),
        "predict": items_of(images, project_id, [*targets, *checks]),
    }
    started_from = None
    if family.approach == FINETUNE:  # a family that trains picks its best epoch on the validation boxes
        write_view(folder / VALIDATION_VIEW, validation)
        inputs["validation_dataset"] = str(folder / VALIDATION_VIEW)
        started_from = warm_start(project_dir, annotation_type, choice, support.classes)
    if started_from is not None:
        start_card = version_card(project_dir, annotation_type, started_from)
        inputs["start_weights"] = str(
            version_dir(project_dir, started_from) / start_card["artefact"]["files"][0]
        )
    try:
        component = component_specs(root, choice, consent, context)
    except DownloadCancelled:
        shutil.rmtree(folder, ignore_errors=True)
        log.write(state="cancelled", finished=now_iso())
        return {"cancelled": True}
    inputs.update(cache_inputs(root, choice))
    inputs.update(source_inputs(root, choice, context))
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
        if outcome.cancelled or not result.get("trained"):
            shutil.rmtree(folder, ignore_errors=True)
            log.write(state="cancelled", finished=now_iso())
            return {"cancelled": True}
        out = folder / "out"
        checked = predicted(out, VALIDATION_FILE, support.classes, images, project_id, split.validation)
        held_out = predicted(out, SUPPORT_FILE, support.classes, images, project_id, split.train)
        boxes = predicted(out, BOXES_FILE, support.classes, images, project_id, [*targets, *checks])
    except AppError as error:
        log.write(state="failed", finished=now_iso(), error=error.code)
        raise
    finally:
        keep_sam_cache(root, choice, list(by_image))
        keep_source_cache(root, project_dir, choice)
    tuned = result.get("tuned")
    if isinstance(tuned, dict):
        choice = replace(
            choice, tuned={key: tuned[key] for key in ("score_threshold", "nms_iou") if key in tuned}
        )
    nms = {image_id: clean_boxes(found, 0.0, choice.nms_iou) for image_id, found in boxes.items()}
    to_recheck = {image_id: nms.pop(image_id) for image_id in checks if image_id in nms}
    kept = clean_all(checked, choice)
    outcomes = calibration_outcomes(
        validation_outcomes(validation, kept),
        validation_outcomes(trained_on, clean_all(held_out, choice)),
    )
    threshold, calibration = score_calibration(*outcomes)
    if calibration["status"] != LIKELY_OK:  # what is missing, as a hint for the screen
        counted = sum(1 for line in [*trained_on, *validation] if line["complete"] or line["absent"])
        calibration["more_images"] = missing_images(*outcomes, counted)
        calibration["images_left"] = len(targets)  # the images that can still be labelled
    number = reserve_number(project_dir)
    answers = answers_from(nms, choice, threshold, number, context.job_id)
    rechecked = answers_from(to_recheck, choice, threshold, number, context.job_id)
    log.write(step=MEASURING)
    measured = measure_reference(
        labels, project_id, annotation_type, entries, nms, groups, choice.score_threshold
    )
    log.write(step=WRITING)
    target = version_dir(project_dir, number) / WEIGHTS_FOLDER
    shutil.move(str(out / WEIGHTS_FOLDER), str(target))
    files = sorted(path for path in target.rglob("*") if path.is_file())
    write_answers(project_dir, number, answers)
    regions = cache_inputs(root, choice).get("cache")
    if regions:  # a family by example: the most useful order of Label, from the regions it cached
        write_order(
            project_dir, number, box_order(Path(str(regions)), targets, list(by_image), entries, groups)
        )
    levels = level_counts(answers, entries)
    licences, research_only = licences_of(family)
    if choice.source is not None:  # a derived version inherits the licences of its source
        inherited = choice.source.card
        licences = list(dict.fromkeys([*licences, *(str(name) for name in inherited.get("licences") or [])]))
        research_only = research_only or bool(inherited.get("research_only"))
    counts = support.counts()
    predict_seconds = float(result.get("predict_seconds") or 0.0)
    card: JsonObject = {
        "type": annotation_type,
        "family": family.id,
        "family_version": family.version,
        "approach": family.approach,
        "created": now_iso(),
        "job": context.job_id,
        "variant": choice.variant["id"],
        "params": choice.params,
        "tuned": dict(choice.tuned),
        "warm_start": started_from,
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
            "boxes": sum(levels.values()),
            **levels,
        },
        "checked": {"images": len(rechecked), "found": found_checks(rechecked, entries)},
        "measure": measured,
        "artefact": {
            "kind": family.artefact,
            "files": [path.relative_to(target.parent).as_posix() for path in files],
            "bytes": sum(path.stat().st_size for path in files),
        },
        "env": {"device": choice.device, "python": outcome.hello.get("python")},
        "timing": {
            "fit_s": result.get("train_seconds"),
            "predict_ms_per_image": round(1000.0 * predict_seconds / max(1, len(boxes) + len(checked)), 2),
            "device": choice.device,
            "seconds": round(time.monotonic() - started, 2),
        },
        "warnings": len(outcome.warnings),
        "licences": licences,
        "research_only": research_only,
    }
    if choice.source is not None:
        card["source"] = choice.source.describe()
    write_card(project_dir, number, card, list(by_image))
    if writes_suggestions(project_dir, annotation_type, number):  # the live loop: no version was made current
        labels.suggest_boxes_many(project_id, iter(answers.items()), annotation_type=annotation_type)
        labels.suggest_checks_many(project_id, iter(rechecked.items()), annotation_type=annotation_type)
    shutil.rmtree(folder, ignore_errors=True)
    log.write(state="done", finished=now_iso(), model=number)
    return {
        "cancelled": False,
        "model": number,
        "type": annotation_type,
        "family": family.id,
        "variant": choice.variant["id"],
        "counts": card["counts"],
        "measure": measured,
        "levels": levels,
        "checked": card["checked"],
        "seconds": card["timing"]["seconds"],
    }


def submit_train(
    scheduler: Scheduler,
    images: Images,
    labels: Labels,
    families: Families,
    devices: DeviceProbe,
    project_id: str,
    annotation_type: str = DETECTION,
    family_id: str = "",
    variant_id: str | None = None,
    device: str = AUTO,
    params: dict[str, Any] | None = None,
    limits: Limits | None = None,
    components: Components | None = None,
    consent: bool = False,
    origin: str = TRAIN_ORIGIN,
) -> Job:
    """Queue a detection training of a project type on the lane of its device.

    Args:
        scheduler: the job queue.
        images: the image store.
        labels: the label store.
        families: the family catalogue.
        devices: the device probe.
        project_id: the project.
        annotation_type: the annotation type (its label must be a set of boxes).
        family_id: the family (a detector that trains in a worker).
        variant_id: the variant, or None for the default of the device.
        device: ``auto`` or a device id.
        params: parameter values; the defaults of the device fill the rest.
        limits: the watchdog times; None uses the defaults.
        components: the component catalogue; None reads the in-tree one.
        consent: whether the person agreed to download the weights of the components of the variant.
        origin: ``train`` (a person asked, the default) or ``auto`` (``ml/auto_learn.py``): the job and its
            run say so.

    Returns:
        The queued ``ml_train`` job.

    Raises:
        ProjectNotFound: if the project does not exist.
        TypeNotFound: if the project does not have the annotation type.
        TypeNotAvailable: if the label of the annotation type is not a set of boxes.
        FamilyNotTrainable: if the family is not a detector that trains in a worker.
        NotEnoughExamples: if no class has ``needs.min_per_class`` boxes.
        WeightsConsentRequired: if the weights of a component must be downloaded and ``consent`` is false.
    """
    require_type(images.projects.get(project_id), annotation_type)
    ensure_box_type(annotation_type)
    choice = choose(families, devices, family_id, variant_id, device, params or {}, components)
    box_support(labels, project_id, annotation_type, choice.family)
    require_consent_all(scheduler.workspace.root, choice.parts, consent)
    choice = attach_source(images, families, devices, components, project_id, annotation_type, choice)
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
    """Run the current detection version on the images nobody labelled (the function the scheduler calls).

    Args:
        images: the image store.
        labels: the label store.
        python: the ML Python.
        project_id: the project.
        annotation_type: the annotation type of boxes.
        choice: the family, variant, device and parameters of the version.
        card: the card of the version.
        limits: the watchdog times.
        context: the job context.

    Returns:
        ``{cancelled, model, predicted, suggested, levels, current}``; ``suggested`` is 0 when another version
        became current meanwhile.
    """
    project_dir = images.projects.path_of(project_id)
    number = int(card["number"])
    classes = [str(name) for name in card["classes"]]
    weights = version_dir(project_dir, number) / str(card["artefact"]["files"][0])
    entries = open_entries(labels, project_id, annotation_type)
    targets = to_suggest(entries)
    inputs: JsonObject = {
        "classes": classes,
        "weights": str(weights),
        "predict": items_of(images, project_id, targets),
    }
    root = images.projects.workspace.root
    component = component_specs(root, choice, False, context)
    inputs.update(cache_inputs(root, choice))
    inputs.update(source_inputs(root, choice, context))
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
    folder = run_dir(root, context.job_id)
    outcome = run_worker(python, spec, folder, context, limits)
    keep_source_cache(root, project_dir, choice)
    if outcome.cancelled:
        shutil.rmtree(folder, ignore_errors=True)
        return {"cancelled": True, "model": number}
    boxes = predicted(folder / "out", BOXES_FILE, classes, images, project_id, targets)
    shutil.rmtree(folder, ignore_errors=True)
    threshold = card.get("levels", {}).get("likely_from")
    nms = {image_id: clean_boxes(found, 0.0, choice.nms_iou) for image_id, found in boxes.items()}
    answers = answers_from(
        nms, choice, float("inf") if threshold is None else float(threshold), number, context.job_id
    )
    current = writes_suggestions(project_dir, annotation_type, number)
    written = (
        labels.suggest_boxes_many(project_id, iter(answers.items()), annotation_type=annotation_type)
        if current
        else 0
    )
    return {
        "cancelled": False,
        "model": number,
        "predicted": len(answers),
        "suggested": written,
        "levels": level_counts(answers, entries),
        "current": current,
    }


def submit_predict(
    scheduler: Scheduler,
    images: Images,
    labels: Labels,
    families: Families,
    devices: DeviceProbe,
    project_id: str,
    annotation_type: str = DETECTION,
    model: int | None = None,
    device: str = AUTO,
    limits: Limits | None = None,
    components: Components | None = None,
) -> Job:
    """Queue the prediction of the current detection version: box suggestions for the images nobody labelled.

    Args:
        scheduler: the job queue.
        images: the image store.
        labels: the label store.
        families: the family catalogue.
        devices: the device probe.
        project_id: the project.
        annotation_type: the annotation type of boxes.
        model: the version (it must be the current one); None takes the current one.
        device: ``auto`` or a device id.
        limits: the watchdog times.
        components: the component catalogue; None reads the in-tree one.

    Returns:
        The queued ``ml_predict`` job.

    Raises:
        ProjectNotFound: if the project does not exist.
        TypeNotFound: if the project does not have the annotation type.
        ModelNotCurrent: if no version is current or another one is.
        ModelNotFound: if the version does not exist.
        ModelNotPredictable: if the version was not made by a detector that predicts in a worker.
        FamilyNotFound: if its family is no longer in the catalogue.
        WeightsConsentRequired: if the weights of a component of the version are no longer downloaded.
    """
    require_type(images.projects.get(project_id), annotation_type)
    ensure_box_type(annotation_type)
    project_dir = images.projects.path_of(project_id)
    current = read_current(project_dir, annotation_type)
    number = current if model is None else model
    if number is None or number != current:
        raise ModelNotCurrent(0 if number is None else number, current)
    card = version_card(project_dir, annotation_type, number)
    family = families.get(str(card["family"]))
    if not is_detector(family) or not card.get("artefact", {}).get("files"):
        raise ModelNotPredictable(number)
    probe = devices.get()
    resolved = resolve_device(device, probe, runnable_kinds(family))
    check_ready(family, probe, resolved)
    variant = next(
        (item for item in family.variants if item["id"] == card["variant"]), {"id": card["variant"]}
    )
    parts = variant_parts(components or Components(), variant) if family.components else ()
    require_consent_all(scheduler.workspace.root, parts, False)
    choice = attach_source(
        images,
        families,
        devices,
        components,
        project_id,
        annotation_type,
        DetectChoice(family, variant, resolved, dict(card["params"]), parts, dict(card.get("tuned") or {})),
        card,
    )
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
    """Measure a version again on the reference images it has now (the function the scheduler calls).

    The version predicts on the images in the evaluation (some left it since it was made, some came), the
    measure is worked out as in the training and kept next to the card, and the answers of those images are
    refreshed so that the errors view agrees with the numbers. No label, suggestion or threshold changes.

    Args:
        images: the image store.
        labels: the label store.
        python: the ML Python.
        project_id: the project.
        annotation_type: the annotation type of boxes.
        choice: the family, variant, device and parameters of the version.
        card: the card of the version.
        limits: the watchdog times.
        context: the job context.

    Returns:
        ``{cancelled, model, measure}``.
    """
    project_dir = images.projects.path_of(project_id)
    number = int(card["number"])
    classes = [str(name) for name in card["classes"]]
    weights = version_dir(project_dir, number) / str(card["artefact"]["files"][0])
    entries = open_entries(labels, project_id, annotation_type)
    targets = [
        image_id
        for image_id, entry in entries.items()
        if entry is not None and entry.in_evaluation and entry.reference is not None
    ]
    inputs: JsonObject = {
        "classes": classes,
        "weights": str(weights),
        "predict": items_of(images, project_id, targets),
    }
    root = images.projects.workspace.root
    component = component_specs(root, choice, False, context)
    inputs.update(cache_inputs(root, choice))
    inputs.update(source_inputs(root, choice, context))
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
    folder = run_dir(root, context.job_id)
    outcome = run_worker(python, spec, folder, context, limits)
    keep_source_cache(root, project_dir, choice)
    if outcome.cancelled:
        shutil.rmtree(folder, ignore_errors=True)
        return {"cancelled": True, "model": number}
    boxes = predicted(folder / "out", BOXES_FILE, classes, images, project_id, targets)
    shutil.rmtree(folder, ignore_errors=True)
    found_groups = load_groups(project_dir)
    groups = {} if found_groups is None else found_groups.by_image
    nms = {image_id: clean_boxes(found, 0.0, choice.nms_iou) for image_id, found in boxes.items()}
    measured = measure_reference(
        labels, project_id, annotation_type, entries, nms, groups, choice.score_threshold
    )
    likely = card.get("levels", {}).get("likely_from")
    fresh = answers_from(
        nms, choice, float("inf") if likely is None else float(likely), number, context.job_id
    )
    write_answers(project_dir, number, {**(read_answers(project_dir, number) or {}), **fresh})
    write_measure(project_dir, number, measured, now_iso())
    return {"cancelled": False, "model": number, "measure": measured}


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
    components: Components | None = None,
) -> Job:
    """Queue "Measure again" of a version of boxes: a new prediction on the reference images it has now.

    Args:
        scheduler: the job queue.
        images: the image store.
        labels: the label store.
        families: the family catalogue.
        devices: the device probe.
        project_id: the project.
        annotation_type: the annotation type of boxes.
        model: the version (any, not only the current one).
        device: ``auto`` or a device id.
        limits: the watchdog times.
        components: the component catalogue; None reads the in-tree one.

    Returns:
        The queued ``ml_measure`` job.

    Raises:
        ProjectNotFound: if the project does not exist.
        TypeNotFound: if the project does not have the annotation type.
        TypeNotAvailable: if the label of the annotation type is not a set of boxes.
        ModelNotFound: if the version does not exist.
        ModelNotPredictable: if the version was not made by a detector that predicts in a worker.
        FamilyNotFound: if its family is no longer in the catalogue.
        WeightsConsentRequired: if the weights of a component of the version are no longer downloaded.
    """
    require_type(images.projects.get(project_id), annotation_type)
    ensure_box_type(annotation_type)
    card = version_card(images.projects.path_of(project_id), annotation_type, model)
    family = families.get(str(card["family"]))
    if not is_detector(family) or not card.get("artefact", {}).get("files"):
        raise ModelNotPredictable(model)
    probe = devices.get()
    resolved = resolve_device(device, probe, runnable_kinds(family))
    check_ready(family, probe, resolved)
    variant = next(
        (item for item in family.variants if item["id"] == card["variant"]), {"id": card["variant"]}
    )
    parts = variant_parts(components or Components(), variant) if family.components else ()
    require_consent_all(scheduler.workspace.root, parts, False)
    choice = attach_source(
        images,
        families,
        devices,
        components,
        project_id,
        annotation_type,
        DetectChoice(family, variant, resolved, dict(card["params"]), parts, dict(card.get("tuned") or {})),
        card,
    )
    run = partial(
        run_measure, images, labels, devices.python, project_id, annotation_type, choice, card, limits
    )
    params = {"type": annotation_type, "model": model, "family": family.id, "device": resolved}
    return scheduler.submit(MEASURE, run, project_id, params, lane=resolved)
