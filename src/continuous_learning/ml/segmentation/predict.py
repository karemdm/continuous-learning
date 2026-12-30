"""The prediction job of a segmentation version: regions or instances for the images nobody has drawn."""

import shutil
from functools import partial
from pathlib import Path

from continuous_learning.core.errors_ml import ModelNotCurrent, ModelNotPredictable
from continuous_learning.core.job import Job
from continuous_learning.core.job_entry import JobContext
from continuous_learning.core.restart import Resume
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.storage import JsonObject
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.classes.filters import ensure_shape_type
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.catalog.components import Components
from continuous_learning.ml.catalog.families import Families, check_ready, runnable_kinds
from continuous_learning.ml.core.finetune_data import items_of, open_entries
from continuous_learning.ml.core.operation import operation_spec, run_operation
from continuous_learning.ml.core.patch_cache import enforce_ceiling, patch_cache_folder
from continuous_learning.ml.core.review_counts import level_counts
from continuous_learning.ml.core.run_folder import run_dir
from continuous_learning.ml.core.runner import Limits
from continuous_learning.ml.core.train_run import PREDICT
from continuous_learning.ml.detection.choice import (
    DINO_ROLE,
    DetectChoice,
    component_specs,
)
from continuous_learning.ml.detection.state import to_suggest
from continuous_learning.ml.envs.devices import AUTO, DeviceProbe, resolve_device
from continuous_learning.ml.segmentation.state import (
    is_segmenter,
    predictable,
    reading_of,
    version_choice,
    version_inputs,
    write_answers_and_suggestions,
)
from continuous_learning.ml.versions.models import (
    read_support,
    version_card,
)
from continuous_learning.ml.versions.versions import (
    read_current,
    suggesting_version,
    writes_suggestions,
)
from continuous_learning.projects.project_models import SEGMENTATION, require_type

RESUME_PREDICT = "segmentation.predict"  # how ``submit_predict`` is named in the ``Resume`` of its job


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
    component = component_specs(root, choice, False, context, True)
    cache = patch_cache_folder(root, choice.params, component.get(DINO_ROLE) or {})
    if cache is not None:
        inputs["cache"] = str(cache)
    spec = operation_spec(context.job_id, choice, choice.device, "predict", component, inputs)
    after = None if cache is None else lambda: enforce_ceiling(root, read_support(project_dir, number) or [])
    if run_operation(python, root, spec, context, limits, after) is None:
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
        "levels": level_counts(answers, entries, "masks"),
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
    components: Components | None = None,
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
        model: the version (it must be the current one, or the newest while none is current); None takes it.
        device: ``auto`` or a device id.
        limits: the watchdog times.
        components: the component catalogue; None reads the in-tree one.

    Returns:
        The queued ``ml_predict`` job, or the same prediction already waiting or running.

    Raises:
        ProjectNotFound: if the project does not exist.
        TypeNotFound: if the project does not have the annotation type.
        TypeNotAvailable: if the label of the annotation type is not a set of polygons and masks.
        ModelNotCurrent: if another version is current, or none is and the newest one is not ``model``.
        ModelNotFound: if the version does not exist.
        ModelNotPredictable: if the version was not made by a segmenter that predicts in a worker.
        FamilyNotFound: if its family is no longer in the catalogue.
        WeightsConsentRequired: if the weights of a component of the version are no longer downloaded.
    """
    require_type(images.projects.get(project_id), annotation_type)
    ensure_shape_type(annotation_type)
    project_dir = images.projects.path_of(project_id)
    answering = suggesting_version(project_dir, annotation_type)  # while none is current, the newest one
    number = answering if model is None else model
    if number is None or number != answering:
        raise ModelNotCurrent(0 if number is None else number, read_current(project_dir, annotation_type))
    card = version_card(project_dir, annotation_type, number)
    family = families.get(str(card["family"]))
    if not is_segmenter(family) or not predictable(family, card):
        raise ModelNotPredictable(number)
    probe = devices.get()
    resolved = resolve_device(device, probe, runnable_kinds(family))
    check_ready(family, probe, resolved)
    choice = version_choice(scheduler.workspace.root, family, card, resolved, components)
    run = partial(
        run_predict, images, labels, devices.python, project_id, annotation_type, choice, card, limits
    )
    params = {"type": annotation_type, "model": number, "family": family.id, "device": resolved}
    resume = Resume(
        RESUME_PREDICT,
        {"project_id": project_id, "annotation_type": annotation_type, "model": number, "device": resolved},
    )
    return scheduler.submit_once(PREDICT, run, project_id, params, lane=resolved, resume=resume)
