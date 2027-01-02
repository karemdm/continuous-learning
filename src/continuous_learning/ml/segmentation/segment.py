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
2. **Split** by every class and the near-duplicate group of each image (``ml/core/split.py``).
3. **Worker** ``fit``: learns, then writes the prediction folders ``validation.<output>/`` and ``<output>/``
   (every image nobody labelled, the reference images among them, and the images to check) and its artefact
   in ``weights/``; a family by example also writes ``support.<output>/``, each support image scored
   leaving itself out.
4. **Files**: read one image at a time and checked by the core (``ml/segmentation/mask_predictions.py``):
   the score threshold and the mask NMS per class for objects; the threshold per class and the stretch to
   the image for regions (the pixels of a class become one region).
5. **Levels**: the score from which a suggestion is *Likely* is calibrated on the validation images and on
   the support images a family by example scored leaving each image out (``support.<output>/``) with the
   rule of ``ml/detection/box_levels.py`` (a mask is right when it overlaps a reference mask of its class by
   IoU 0.5; a region when its pixels do, against the union of the objects of the class), counted only where
   a wrong guess would be seen: the images marked complete and the classes marked absent. A family whose
   regions are hard masks (``provides_scores: false``) has no score, so every region is *Uncertain*.
6. **Measure**: the reference images still in the evaluation are measured on the predictions the worker wrote
   for them (``ml/segmentation/measure.py``): mask mAP50 for objects, mIoU for regions, with the
   intervals of the group bootstrap; the views of the worst images are kept next to the card.
7. **Version**: ``models/m<N>/`` gets the artefact, the answers (``answers.json``: per image the class, score,
   level, box and area of each suggestion, no pixels) and the immutable card. While no version was made
   current (the live loop) the answers are written as suggestions of kind ``mask`` or ``region``; once a
   person made one current only that version writes them. The most useful order of a version of regions with
   scores (``ml/segmentation/region_order.py``, most uncertain cells first) is kept only while
   ``WRITES_ORDER`` is on; it is off because the replay found no steady saving against random order. No
   order is written from the cached regions of a family by example either: that order (farthest first) is
   the k-center arm of the same replay.
8. **Check**: on an image marked as having no object (complete with no shape, or a class marked absent with
   no shape) the masks and regions that contradict the mark become suggestions with ``check: true``
   (``ml/segmentation/mask_checks.py``), as for detection; the label does not change until a person answers
   them, and the card only counts them (``checked``).

**Predict** (``submit_predict``): the current version runs again on the images nobody labelled and writes
their suggestions; a cancel keeps what was there.
"""

import shutil
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path
from typing import Any

from continuous_learning.core.errors import AppError
from continuous_learning.core.job import Job
from continuous_learning.core.job_entry import JobContext
from continuous_learning.core.phases import MEASURE, WRITE, announce
from continuous_learning.core.restart import Resume
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.storage import JsonObject, utc_now
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.classes.filters import ensure_shape_type
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.catalog.families import Families
from continuous_learning.ml.catalog.weights import require_consent_all
from continuous_learning.ml.core.finetune_choice import FINETUNE
from continuous_learning.ml.core.finetune_data import items_of, open_entries
from continuous_learning.ml.core.operation import operation_spec
from continuous_learning.ml.core.patch_cache import enforce_ceiling, patch_cache_folder
from continuous_learning.ml.core.resume import drop_run
from continuous_learning.ml.core.review_counts import level_counts
from continuous_learning.ml.core.run_folder import run_dir
from continuous_learning.ml.core.runner import Limits, run_worker
from continuous_learning.ml.core.split import Split, split_support
from continuous_learning.ml.core.train_run import (
    TRAIN,
    lines_by_image,
    load_groups_by_image,
    settings_text,
    start_log,
)
from continuous_learning.ml.detection.box_data import (
    VIEW_FILE,
    line_classes,
    view_lines,
    write_view,
)
from continuous_learning.ml.detection.box_levels import (
    calibration_outcomes,
    missing_images,
    score_calibration,
    wrong_too_often,
)
from continuous_learning.ml.detection.choice import (
    DINO_ROLE,
    MATCHING,
    DetectChoice,
    choose,
    component_specs,
)
from continuous_learning.ml.detection.inputs import cache_inputs, keep_sam_cache
from continuous_learning.ml.detection.state import to_check, to_suggest
from continuous_learning.ml.embeddings.heads import LIKELY_OK
from continuous_learning.ml.envs.devices import AUTO, DeviceProbe
from continuous_learning.ml.segmentation.card import segment_card, segment_result
from continuous_learning.ml.segmentation.derived import (
    BOXES_FILE,
    derives,
    read_source,
    write_boxes,
)
from continuous_learning.ml.segmentation.mask_checks import check_marked
from continuous_learning.ml.segmentation.mask_data import (
    rasterise,
    rasterised,
)
from continuous_learning.ml.segmentation.mask_predictions import (
    DEFAULT_REGION_THRESHOLD,
)
from continuous_learning.ml.segmentation.measure import Reading as MeasureReading
from continuous_learning.ml.segmentation.measure import (
    measure_reference,
    write_matches,
    write_views,
)
from continuous_learning.ml.segmentation.region_order import region_order
from continuous_learning.ml.segmentation.state import (
    BASELINE_FOLDER,
    SUPPORT,
    VALIDATION,
    WEIGHTS_FOLDER,
    WRITES_ORDER,
    SegmentRun,
    is_segmenter,
    mask_support,
    measure_baseline,
    outcomes_of,
    reading_of,
    write_answers_and_suggestions,
)
from continuous_learning.ml.versions.lineage import version_lineage
from continuous_learning.ml.versions.models import check_ids, reserve_number, version_dir, write_card
from continuous_learning.ml.versions.versions import (
    FINDING,
    MEASURING,
    READING,
    TRAIN_ORIGIN,
    WRITING,
    write_answers,
    write_order,
    writes_suggestions,
)
from continuous_learning.projects.project_models import SEGMENTATION, require_type

RESUME_TRAIN = "segmentation.train"  # how ``submit_train`` is named in the ``Resume`` of its job


def read_examples(run: SegmentRun) -> None:
    """Read the examples, split them and open the run log.

    Args:
        run: the state; it gets the source, the support, the reading, the groups, the split and the log.

    Raises:
        NotEnoughExamples: if no class has enough objects.
    """
    family = run.choice.family
    images, project_id = run.images, run.project_id
    run.source = read_source(images, project_id, run.annotation_type) if derives(family) else None
    run.support = mask_support(run.labels, project_id, run.annotation_type, family, run.source)
    run.reading = reading_of(run.choice, run.support.classes)
    run.by_image = lines_by_image(run.support.lines)
    run.groups = load_groups_by_image(run.project_dir)
    run.image_classes = {image_id: line_classes(line) for image_id, line in run.by_image.items()}
    seed = int(run.choice.params.get("seed", 0))
    if run.source is None:
        share = float(run.choice.params.get("validation_share", 0.2))
        run.split = split_support(run.image_classes, run.groups, share, seed)
    else:  # nothing is trained, so every image with masks is free to calibrate the levels
        run.split = Split([], sorted(run.by_image), seed, 1.0)
    run.log = start_log(
        run.project_dir,
        run.context.job_id,
        run.annotation_type,
        run.choice,
        run.split.describe(run.image_classes, run.groups),
        {"images": len(run.support.lines), "objects": int(run.support.counts()["instances"])},
        {"origin": run.origin, "step": READING},
        run.context,
    )


def write_inputs(run: SegmentRun) -> None:
    """Write the dataset views and gather the inputs of the worker that need no component.

    Args:
        run: the state; it gets the run folder, the views, the targets, the images to check and the inputs.
    """
    family = run.choice.family
    folder = run.folder = run_dir(run.root, run.context.job_id)
    prepare: Callable[[Sequence[JsonObject]], list[JsonObject]] = (
        partial(rasterise, folder=folder) if rasterised(family.needs) else list
    )
    pick = run.split
    rows = [run.by_image[i] for i in pick.train]
    run.trained_on = prepare(view_lines(run.images, run.project_id, rows, run.groups))
    rows = [run.by_image[i] for i in pick.validation]
    run.validation = prepare(view_lines(run.images, run.project_id, rows, run.groups))
    write_view(folder / VIEW_FILE, run.trained_on)
    run.entries = open_entries(run.labels, run.project_id, run.annotation_type)
    run.targets = to_suggest(run.entries)
    run.checks = to_check(run.entries)
    run.inputs = {
        "classes": run.support.classes,
        "dataset": str(folder / VIEW_FILE),
        "validation": items_of(run.images, run.project_id, pick.validation),
        "predict": items_of(run.images, run.project_id, [*run.targets, *run.checks]),
    }
    if family.approach == FINETUNE:  # a family that trains picks its best epoch on the validation images
        write_view(folder / "validation.jsonl", run.validation)
        run.inputs["validation_dataset"] = str(folder / "validation.jsonl")


def make_spec(run: SegmentRun) -> None:
    """Resolve the components, add the caches and the source boxes and make the worker spec.

    Args:
        run: the state; it gets the full inputs, the patch cache and the spec.
    """
    choice, family, folder = run.choice, run.choice.family, run.folder
    component = component_specs(run.root, choice, run.consent, run.context)
    run.cache = patch_cache_folder(run.root, choice.params, component.get(DINO_ROLE) or {})
    if run.cache is not None:
        run.inputs["cache"] = str(run.cache)
    if run.source is not None:
        write_boxes(folder / BOXES_FILE, run.source)
        run.inputs["boxes"] = str(folder / BOXES_FILE)
        run.inputs.update(cache_inputs(run.root, choice))
        run.inputs.pop("cache", None)
    elif family.approach == MATCHING:  # the SAM embeddings of the support images; the regions keep masks
        run.inputs.update(
            {name: value for name, value in cache_inputs(run.root, choice).items() if name == "sam_cache"}
        )
    run.spec = operation_spec(run.context.job_id, choice, choice.device, "fit", component, run.inputs)
    run.log.write(step=FINDING)


def fit_worker(run: SegmentRun) -> bool:
    """Run the worker and keep the caches it used.

    Args:
        run: the state; it gets the outcome, the result and the output folder.

    Returns:
        False when the job was cancelled or the worker did not train (the run is then cancelled).
    """
    outcome = run_worker(run.python, run.spec, run.folder, run.context, run.limits, run.log)
    run.outcome, run.result = outcome, outcome.result
    if run.cache is not None:
        enforce_ceiling(run.root, list(run.by_image))
    if run.source is not None or run.choice.family.approach == MATCHING:
        keep_sam_cache(run.root, run.choice, list(run.by_image) if run.source is None else [])
    if outcome.cancelled or not run.result.get("trained"):
        run.log.tell_kept(run.context)
        drop_run(run.folder, run.context)
        if not run.context.resumes_later():  # the run log stays running for the job that goes on
            run.log.write(state="cancelled", finished=utc_now())
        return False
    run.out = run.folder / "out"
    return True


def calibrate_levels(run: SegmentRun) -> None:
    """Calibrate the score from which a suggestion is Likely on the validation and held-out support images.

    The support images count only when the worker scored them leaving each image out (``support.<output>/``,
    a family by example); a family that trains writes no such folder.

    Args:
        run: the state; it gets the threshold and its calibration, with ``more_images``, ``wrong_too_often``
            and ``images_left`` as a hint for the screen when Likely could not be calibrated.
    """
    reading = run.reading
    outcomes = calibration_outcomes(
        outcomes_of(run.validation, run.out / f"{VALIDATION}{reading.folder}", reading),
        outcomes_of(run.trained_on, run.out / f"{SUPPORT}{reading.folder}", reading),
    )
    run.threshold, run.calibration = score_calibration(*outcomes)
    if run.calibration["status"] != LIKELY_OK:  # what is missing, as a hint for the screen
        counted = sum(1 for line in [*run.trained_on, *run.validation] if line["complete"] or line["absent"])
        run.calibration["more_images"] = missing_images(*outcomes, counted)
        run.calibration["wrong_too_often"] = wrong_too_often(*outcomes)
        run.calibration["images_left"] = len(run.targets)  # the images that can still be labelled


def measure_version(run: SegmentRun) -> None:
    """Reserve the number, write the answers, suggestions and checks and measure the version and its baseline.

    Args:
        run: the state; it gets the number, the answers, the checks, the measure and the baseline.
    """
    reading, images = run.reading, run.images
    run.number = reserve_number(run.project_dir, run.context.job_id)
    run.live = writes_suggestions(run.project_dir, run.annotation_type, run.number)
    run.answers = write_answers_and_suggestions(
        images,
        run.labels,
        run.project_id,
        run.annotation_type,
        reading,
        run.out / reading.folder,
        run.targets,
        run.threshold,
        run.number,
        run.context.job_id,
        run.live,
        asked={*run.targets, *run.checks},
    )
    run.checked = check_marked(
        images,
        run.labels,
        run.project_id,
        run.annotation_type,
        reading,
        run.out / reading.folder,
        run.checks,
        run.entries,
        run.threshold,
        run.number,
        run.context.job_id,
        run.live,
    )
    if run.live:
        run.labels.link_suggestion_tracks(run.project_id, annotation_type=run.annotation_type)
    run.log.write(step=MEASURING)
    announce(run.context, MEASURE)
    ids = (run.labels, run.project_dir, run.project_id, run.annotation_type, images.active(run.project_id))
    run.measured = measure_reference(
        MeasureReading(
            *ids,
            run.out / reading.folder,
            reading.classes,
            {**dict.fromkeys(reading.classes, reading.region_threshold), **reading.thresholds},
            reading.nms_iou,
        ),
        reading.output,
        run.entries,
        run.groups,
        reading.score_threshold,
        list(run.by_image),
    )
    run.baseline = measure_baseline(
        MeasureReading(
            *ids,
            run.folder / BASELINE_FOLDER,
            reading.classes,
            dict.fromkeys(reading.classes, DEFAULT_REGION_THRESHOLD),
            reading.nms_iou,
        ),
        reading.output,
        run.trained_on,
        run.entries,
        run.groups,
        list(run.by_image),
    )


def write_version(run: SegmentRun) -> JsonObject:
    """Write the artefact, the answers, the order, the card and the views of the version.

    Args:
        run: the state.

    Returns:
        The result of the job.
    """
    reading = run.reading
    run.log.write(step=WRITING)
    announce(run.context, WRITE)
    run.target = version_dir(run.project_dir, run.number) / WEIGHTS_FOLDER
    run.files = []
    if run.source is None:
        shutil.move(str(run.out / WEIGHTS_FOLDER), str(run.target))
        run.files = sorted(path for path in run.target.rglob("*") if path.is_file())
    write_answers(run.project_dir, run.number, run.answers)
    if WRITES_ORDER and reading.output == "region_probs" and reading.provides_scores:
        ordered = region_order(
            run.out / reading.folder, run.targets, reading.classes, run.entries, run.groups
        )
        write_order(run.project_dir, run.number, ordered)
    run.levels = level_counts(run.answers, run.entries, "masks")
    card = segment_card(run)
    card["lineage"] = version_lineage(run.python, run.choice.parts)
    write_card(run.project_dir, run.number, card, list(run.by_image), check_ids(run.entries), run.entries)
    measured = run.measured
    write_views(run.project_dir, run.number, measured.images, measured.maps)
    write_matches(run.project_dir, run.number, measured.matches)
    shutil.rmtree(run.folder, ignore_errors=True)
    run.log.write(state="done", finished=utc_now(), model=run.number)
    return segment_result(run, card)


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
        ``{cancelled, model, type, family, variant, output, counts, measure, levels, checked, seconds}``;
        only ``cancelled`` after a cancel.

    Raises:
        NotEnoughExamples: if no class has enough objects when the job starts.
        WorkerProtocol: if the worker wrote a file the core refuses.
    """
    run = SegmentRun(
        images, labels, python, project_id, annotation_type, choice, limits, context, consent, origin
    )
    read_examples(run)
    write_inputs(run)
    make_spec(run)
    try:
        if not fit_worker(run):
            return {"cancelled": True}
        calibrate_levels(run)
        measure_version(run)
    except AppError as error:
        run.log.write(state="failed", finished=utc_now(), error=error.code, error_params=error.public_params)
        raise
    return write_version(run)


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
        The queued ``ml_train`` job, or the same training (same settings) already waiting or running.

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
    require_consent_all(scheduler.workspace.root, choice.parts, consent, choice.family.research_terms())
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
        "settings": settings_text(choice.params),  # two trainings with other settings are not twins
    }
    if origin != TRAIN_ORIGIN:
        job_params["origin"] = origin
    resume = Resume(
        RESUME_TRAIN,
        {
            "project_id": project_id,
            "annotation_type": annotation_type,
            "family_id": family_id,
            "variant_id": variant_id,
            "device": choice.device,
            "params": dict(params or {}),
            "consent": consent,
            "origin": origin,
        },
    )
    return scheduler.submit_once(TRAIN, run, project_id, job_params, lane=choice.device, resume=resume)
