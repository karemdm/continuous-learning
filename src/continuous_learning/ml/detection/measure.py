"""Measuring a detection version on the reference images, and the errors of one image."""

import shutil
from collections.abc import Mapping, Sequence
from functools import partial
from pathlib import Path

from continuous_learning.core.errors_ml import (
    ModelNotPredictable,
)
from continuous_learning.core.phases import MEASURE as MEASURE_PHASE
from continuous_learning.core.phases import announce
from continuous_learning.core.restart import Resume
from continuous_learning.core.scheduler import Job, JobContext, Scheduler
from continuous_learning.core.storage import JsonObject, utc_now
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.classes.filters import ensure_box_type
from continuous_learning.labeling.classes.label_index import LabelEntry
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.catalog.components import Components, variant_parts
from continuous_learning.ml.catalog.families import (
    Families,
    check_ready,
    runnable_kinds,
)
from continuous_learning.ml.catalog.self_check import run_dir
from continuous_learning.ml.catalog.weights import require_consent_all
from continuous_learning.ml.core.groups import load_groups
from continuous_learning.ml.core.resume import drop_run
from continuous_learning.ml.core.runner import Limits, run_worker
from continuous_learning.ml.core.train_run import MEASURE
from continuous_learning.ml.detection.box_errors import errors_page
from continuous_learning.ml.detection.box_matching import Detection, ImageBoxes, Reference
from continuous_learning.ml.detection.box_predictions import (
    BOXES_FILE,
    PredictedBox,
    clean_boxes,
)
from continuous_learning.ml.detection.choice import (
    BOXES_KIND,
    DetectChoice,
    component_specs,
    is_detector,
)
from continuous_learning.ml.detection.finetune_choice import worker_spec
from continuous_learning.ml.detection.finetune_data import items_of, open_entries
from continuous_learning.ml.detection.inputs import (
    attach_source,
    cache_inputs,
    keep_source_cache,
    source_inputs,
)
from continuous_learning.ml.detection.state import answers_from, predicted
from continuous_learning.ml.embeddings.heads import UNCERTAIN
from continuous_learning.ml.envs.devices import AUTO, DeviceProbe, resolve_device
from continuous_learning.ml.measure.boxes import (
    REFERENCE,
    SUBSET_CAP,
    evaluation_subset,
    measure_boxes,
)
from continuous_learning.ml.measure.measure import SEED
from continuous_learning.ml.versions.models import (
    version_card,
    version_dir,
    write_measure,
)
from continuous_learning.ml.versions.versions import (
    read_answers,
    write_answers,
)
from continuous_learning.projects.project_models import require_type

RESUME_MEASURE = "detection.measure"  # how ``submit_measure`` is named in the ``Resume`` of its job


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
        drop_run(folder, context)
        return {"cancelled": True, "model": number}
    boxes = predicted(folder / "out", BOXES_FILE, classes, images, project_id, targets)
    shutil.rmtree(folder, ignore_errors=True)
    announce(context, MEASURE_PHASE)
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
    write_measure(project_dir, number, measured, utc_now())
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
    resume = Resume(
        RESUME_MEASURE,
        {"project_id": project_id, "annotation_type": annotation_type, "model": model, "device": resolved},
    )
    return scheduler.submit(MEASURE, run, project_id, params, lane=resolved, resume=resume)
