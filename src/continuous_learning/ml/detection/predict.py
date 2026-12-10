"""The prediction job of a detection version: boxes for the images nobody has drawn."""

import shutil
from functools import partial
from pathlib import Path

from continuous_learning.core.errors_ml import (
    ModelNotCurrent,
    ModelNotPredictable,
)
from continuous_learning.core.phases import SUGGEST, announce
from continuous_learning.core.restart import Resume
from continuous_learning.core.scheduler import Job, JobContext, Scheduler
from continuous_learning.core.storage import JsonObject
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.classes.filters import ensure_box_type
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.catalog.components import Components, variant_parts
from continuous_learning.ml.catalog.families import (
    Families,
    check_ready,
    runnable_kinds,
)
from continuous_learning.ml.catalog.self_check import run_dir
from continuous_learning.ml.catalog.weights import require_consent_all
from continuous_learning.ml.core.resume import drop_run
from continuous_learning.ml.core.review_counts import level_counts
from continuous_learning.ml.core.runner import Limits, run_worker
from continuous_learning.ml.core.train_run import PREDICT
from continuous_learning.ml.detection.box_predictions import (
    BOXES_FILE,
    clean_boxes,
)
from continuous_learning.ml.detection.choice import DetectChoice, component_specs, is_detector
from continuous_learning.ml.detection.finetune_choice import worker_spec
from continuous_learning.ml.detection.finetune_data import items_of, open_entries
from continuous_learning.ml.detection.inputs import (
    attach_source,
    cache_inputs,
    keep_source_cache,
    source_inputs,
)
from continuous_learning.ml.detection.state import answers_from, predicted, to_suggest
from continuous_learning.ml.envs.devices import AUTO, DeviceProbe, resolve_device
from continuous_learning.ml.versions.models import (
    version_card,
    version_dir,
)
from continuous_learning.ml.versions.versions import (
    read_current,
    writes_suggestions,
)
from continuous_learning.projects.project_models import DETECTION, require_type

RESUME_PREDICT = "detection.predict"  # how ``submit_predict`` is named in the ``Resume`` of its job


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
        drop_run(folder, context)
        return {"cancelled": True, "model": number}
    boxes = predicted(folder / "out", BOXES_FILE, classes, images, project_id, targets)
    shutil.rmtree(folder, ignore_errors=True)
    threshold = card.get("levels", {}).get("likely_from")
    nms = {image_id: clean_boxes(found, 0.0, choice.nms_iou) for image_id, found in boxes.items()}
    answers = answers_from(
        nms, choice, float("inf") if threshold is None else float(threshold), number, context.job_id
    )
    current = writes_suggestions(project_dir, annotation_type, number)
    if current:
        announce(context, SUGGEST)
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
        "levels": level_counts(answers, entries, "boxes"),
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
    resume = Resume(
        RESUME_PREDICT,
        {"project_id": project_id, "annotation_type": annotation_type, "model": number, "device": resolved},
    )
    return scheduler.submit(PREDICT, run, project_id, params, lane=resolved, resume=resume)
