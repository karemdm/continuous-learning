"""The measure job of a segmentation version: its measure on the images kept to measure."""

import shutil
from dataclasses import replace
from functools import partial
from pathlib import Path

from continuous_learning.core.errors_ml import ModelNotPredictable
from continuous_learning.core.job import Job
from continuous_learning.core.job_entry import JobContext
from continuous_learning.core.phases import MEASURE as MEASURE_PHASE
from continuous_learning.core.phases import announce
from continuous_learning.core.restart import Resume
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.storage import JsonObject, utc_now
from continuous_learning.data.groups import load_groups
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.classes.filters import ensure_shape_type
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.catalog.components import Components
from continuous_learning.ml.catalog.families import Families, check_ready, runnable_kinds
from continuous_learning.ml.core.finetune_data import items_of, open_entries
from continuous_learning.ml.core.operation import operation_spec, run_operation
from continuous_learning.ml.core.patch_cache import enforce_ceiling, patch_cache_folder
from continuous_learning.ml.core.run_folder import run_dir
from continuous_learning.ml.core.runner import Limits
from continuous_learning.ml.core.train_run import MEASURE
from continuous_learning.ml.detection.choice import (
    DINO_ROLE,
    DetectChoice,
    component_specs,
)
from continuous_learning.ml.envs.devices import AUTO, DeviceProbe, resolve_device
from continuous_learning.ml.segmentation.measure import Reading as MeasureReading
from continuous_learning.ml.segmentation.measure import (
    choose_reference,
    measure_reference,
    write_matches,
    write_views,
)
from continuous_learning.ml.segmentation.state import (
    is_segmenter,
    predictable,
    reading_of,
    version_choice,
    version_inputs,
)
from continuous_learning.ml.versions.models import (
    check_ids,
    read_support,
    require_model_files,
    version_card,
    write_measure,
)
from continuous_learning.projects.project_models import require_type

RESUME_MEASURE = "segmentation.measure"  # how ``submit_measure`` is named in the ``Resume`` of its job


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

    The images still in the evaluation (some left it since it was made, some came) are cut to the frozen
    subset of the measure before the version predicts (``choose_reference``), so the worker predicts only the
    images that are measured; the measure and the views of the Measure tab are made as in the training and
    replace the ones kept with the version. No label, suggestion or answer changes.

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
    measure_reading = MeasureReading(
        labels,
        project_dir,
        project_id,
        annotation_type,
        images.load(project_id),
        folder / "out" / reading.folder,
        reading.classes,
        {**dict.fromkeys(reading.classes, reading.region_threshold), **reading.thresholds},
        reading.nms_iou,
    )
    found_groups = load_groups(project_dir)
    groups = {} if found_groups is None else found_groups.by_image
    examples = read_support(project_dir, number) or []
    subset = choose_reference(measure_reading, entries, examples, groups)
    inputs: JsonObject = {
        "classes": classes,
        **version_inputs(images, project_id, annotation_type, choice.family, card, folder),
        "predict": items_of(images, project_id, subset.ids),
    }
    component = component_specs(root, choice, False, context, True)
    cache = patch_cache_folder(root, choice.params, component.get(DINO_ROLE) or {})
    if cache is not None:
        inputs["cache"] = str(cache)
    spec = operation_spec(context.job_id, choice, choice.device, "predict", component, inputs)
    after = None if cache is None else lambda: enforce_ceiling(root, read_support(project_dir, number) or [])
    keep = False  # a cancelled run folder is already dropped, or kept for the job that goes on
    try:
        if run_operation(python, root, spec, context, limits, after) is None:
            keep = True
            return {"cancelled": True, "model": number}
        announce(context, MEASURE_PHASE)
        measured = measure_reference(
            replace(measure_reading, records=images.load(project_id)),  # an image deleted since is left out
            reading.output,
            entries,
            groups,
            reading.score_threshold,
            examples,
            subset,
        )
    finally:
        if not keep:
            shutil.rmtree(folder, ignore_errors=True)
    write_views(project_dir, number, measured.images, measured.maps)
    write_matches(project_dir, number, measured.matches)
    write_measure(project_dir, number, measured.summary, utc_now(), check_ids(entries))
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
    components: Components | None = None,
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
        components: the component catalogue; None reads the in-tree one.

    Returns:
        The queued ``ml_measure`` job, or the same measure already waiting or running.

    Raises:
        ProjectNotFound: if the project does not exist.
        TypeNotFound: if the project does not have the annotation type.
        TypeNotAvailable: if the label of the annotation type is not a set of polygons and masks.
        ModelNotFound: if the version does not exist.
        ModelNotPredictable: if the version was not made by a segmenter that predicts in a worker.
        ModelFilesMissing: if the version misses a file of its model (an archive imported without them).
        FamilyNotFound: if its family is no longer in the catalogue.
        WeightsConsentRequired: if the weights of a component of the version are no longer downloaded.
    """
    require_type(images.projects.get(project_id), annotation_type)
    ensure_shape_type(annotation_type)
    project_dir = images.projects.path_of(project_id)
    card = version_card(project_dir, annotation_type, model)
    family = families.get(str(card["family"]))
    if not is_segmenter(family) or not predictable(family, card):
        raise ModelNotPredictable(model)
    require_model_files(project_dir, card)
    probe = devices.get()
    resolved = resolve_device(device, probe, runnable_kinds(family))
    check_ready(family, probe, resolved)
    choice = version_choice(scheduler.workspace.root, family, card, resolved, components)
    run = partial(
        run_measure, images, labels, devices.python, project_id, annotation_type, choice, card, limits
    )
    params = {"type": annotation_type, "model": model, "family": family.id, "device": resolved}
    resume = Resume(
        RESUME_MEASURE,
        {"project_id": project_id, "annotation_type": annotation_type, "model": model, "device": resolved},
    )
    return scheduler.submit_once(MEASURE, run, project_id, params, lane=resolved, resume=resume)
