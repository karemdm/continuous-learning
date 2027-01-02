"""Detection jobs: ``ml_train`` makes a version of an annotation type of boxes, ``ml_predict`` refreshes it.

A detection family (``produces: boxes``, docs/models/README.md 2.3) runs in the ML Python on the lane of its
device; the server prepares the data, follows the protocol and keeps the results. NumPy only here.

**Train** (``submit_train``, then ``run_train``):

1. **Data**: the dataset view of the type (``Labels.box_dataset``: the boxes a person drew, corrected or
   confirmed, ``complete`` and ``absent``, of the images marked complete only: an In progress image is left
   out; never a reference box or a guess), restricted to the classes with at least ``needs.min_per_class``
   boxes (``ml/detection/box_data.py``). Each version learns from all of it (full replay).
2. **Split**: training and validation by every class of each image and by near-duplicate group
   (``ml/core/split.py``), with the seed of the parameters. The training images go to the worker as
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
   ``ml/measure/boxes.py`` (the boxes after NMS, before the score threshold; recall and precision at
   the threshold).
7. **Version**: ``models/m<N>/`` gets the artefact, the answers (``answers.json``: the boxes of every image,
   with their level) and the immutable card (family, variant, parameters, counts, levels, measure, timing,
   licences). While no version was made current (the live loop, as in classification) the answers are
   written as suggestions of kind ``box``; once a person made one current (``ml/versions/promote.py``), only
   that version writes them.
8. **Check**: on an image marked as having no object (complete with no box, or a class marked absent with no
   box; ``to_check``) the boxes kept after the score threshold that contradict the mark become suggestions
   with ``check: true`` (``Labels.suggest_checks_many``), under the same rule as the suggestions; the label
   does not change until a person answers them. They are not part of ``answers.json`` and the card only
   counts them (``checked``). An image with boxes and the ``complete`` mark is never predicted again. The
   suggestions of the frames of each video are then linked into tracks (``labeling/suggestion_tracks.py``).

**Predict** (``submit_predict``): the current version runs again on the images nobody labelled and writes
their suggestions; a cancel keeps what was there.
"""

import shutil
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any

from continuous_learning.core.download import DownloadCancelled
from continuous_learning.core.errors import AppError
from continuous_learning.core.errors_ml import (
    ModelNotFound,
)
from continuous_learning.core.job import Job
from continuous_learning.core.job_entry import JobContext
from continuous_learning.core.phases import MEASURE, SUGGEST, WRITE, announce
from continuous_learning.core.restart import Resume
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.storage import JsonObject, utc_now
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.classes.filters import ensure_box_type
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.catalog.components import Components
from continuous_learning.ml.catalog.families import (
    Families,
)
from continuous_learning.ml.catalog.weights import require_consent_all
from continuous_learning.ml.core.finetune_choice import FINETUNE
from continuous_learning.ml.core.finetune_data import items_of, open_entries
from continuous_learning.ml.core.operation import operation_spec
from continuous_learning.ml.core.resume import drop_run
from continuous_learning.ml.core.review_counts import level_counts
from continuous_learning.ml.core.run_folder import run_dir
from continuous_learning.ml.core.runner import Limits, run_worker
from continuous_learning.ml.core.split import split_support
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
    validation_outcomes,
    wrong_too_often,
)
from continuous_learning.ml.detection.box_order import box_order
from continuous_learning.ml.detection.box_predictions import (
    BOXES_FILE,
    clean_boxes,
)
from continuous_learning.ml.detection.card import detect_card, detect_result
from continuous_learning.ml.detection.choice import (
    DetectChoice,
    choose,
    component_specs,
)
from continuous_learning.ml.detection.inputs import (
    attach_source,
    cache_inputs,
    keep_sam_cache,
    keep_source_cache,
    source_inputs,
)
from continuous_learning.ml.detection.measure import measure_reference
from continuous_learning.ml.detection.measured_boxes import write_measured_boxes
from continuous_learning.ml.detection.state import (
    DetectRun,
    answers_from,
    box_support,
    clean_all,
    predicted,
    to_check,
    to_suggest,
)
from continuous_learning.ml.embeddings.heads import LIKELY_OK
from continuous_learning.ml.envs.devices import AUTO, DeviceProbe
from continuous_learning.ml.versions.lineage import version_lineage
from continuous_learning.ml.versions.models import (
    check_ids,
    reserve_number,
    version_card,
    version_dir,
    write_card,
)
from continuous_learning.ml.versions.versions import (
    FINDING,
    MEASURING,
    READING,
    TRAIN_ORIGIN,
    WRITING,
    read_current,
    write_answers,
    write_order,
    writes_suggestions,
)
from continuous_learning.projects.project_models import DETECTION, require_type

RESUME_TRAIN = "detection.train"  # how ``submit_train`` is named in the ``Resume`` of its job

VALIDATION_FILE = "validation.boxes.jsonl"

SUPPORT_FILE = (
    "support.boxes.jsonl"  # a family by example: the support boxes, each image scored without itself
)

WEIGHTS_FOLDER = "weights"

VALIDATION_VIEW = "validation.jsonl"  # a family that trains: the boxes of the validation images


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


def read_examples(run: DetectRun) -> None:
    """Read the examples, split them and open the run log.

    Args:
        run: the state; it gets the support, the groups, the split and the log.

    Raises:
        NotEnoughExamples: if no class has enough boxes.
    """
    run.support = box_support(run.labels, run.project_id, run.annotation_type, run.choice.family)
    run.by_image = lines_by_image(run.support.lines)
    run.groups = load_groups_by_image(run.project_dir)
    run.image_classes = {image_id: line_classes(line) for image_id, line in run.by_image.items()}
    params = run.choice.params
    run.split = split_support(
        run.image_classes, run.groups, float(params.get("validation_share", 0.2)), int(params.get("seed", 0))
    )
    run.log = start_log(
        run.project_dir,
        run.context.job_id,
        run.annotation_type,
        run.choice,
        run.split.describe(run.image_classes, run.groups),
        {"images": len(run.support.lines), "boxes": int(run.support.counts()["instances"])},
        {"origin": run.origin, "step": READING},
        run.context,
    )


def write_inputs(run: DetectRun) -> None:
    """Write the dataset views and gather the inputs of the worker that need no component.

    Args:
        run: the state; it gets the run folder, the views, the targets and the inputs.
    """
    folder = run.folder = run_dir(run.root, run.context.job_id)
    pick = run.split
    rows = [run.by_image[i] for i in pick.train]
    run.trained_on = view_lines(run.images, run.project_id, rows, run.groups)
    write_view(folder / VIEW_FILE, run.trained_on)
    rows = [run.by_image[i] for i in pick.validation]
    run.validation = view_lines(run.images, run.project_id, rows, run.groups)
    run.entries = open_entries(run.labels, run.project_id, run.annotation_type)
    run.targets = to_suggest(run.entries)
    run.checks = to_check(run.entries)
    run.inputs = {
        "classes": run.support.classes,
        "dataset": str(folder / VIEW_FILE),
        "validation": items_of(run.images, run.project_id, pick.validation),
        "predict": items_of(run.images, run.project_id, [*run.targets, *run.checks]),
    }
    if run.choice.family.approach == FINETUNE:  # a family that trains picks its best epoch on the validation
        write_view(folder / VALIDATION_VIEW, run.validation)
        run.inputs["validation_dataset"] = str(folder / VALIDATION_VIEW)
        run.started_from = warm_start(run.project_dir, run.annotation_type, run.choice, run.support.classes)
    if run.started_from is not None:
        start_card = version_card(run.project_dir, run.annotation_type, run.started_from)
        run.inputs["start_weights"] = str(
            version_dir(run.project_dir, run.started_from) / start_card["artefact"]["files"][0]
        )


def cancel_run(run: DetectRun) -> None:
    """Remove the run folder and mark the run log cancelled, unless the job goes on at the next start.

    Args:
        run: the state.
    """
    run.log.tell_kept(run.context)
    drop_run(run.folder, run.context)
    if not run.context.resumes_later():  # the run log stays running for the job that goes on
        run.log.write(state="cancelled", finished=utc_now())


def make_spec(run: DetectRun) -> bool:
    """Resolve the components and make the worker spec.

    Args:
        run: the state; it gets the full inputs and the spec.

    Returns:
        False when the person cancelled the download of the weights (the run is then cancelled).
    """
    choice = run.choice
    try:
        component = component_specs(run.root, choice, run.consent, run.context)
    except DownloadCancelled:
        cancel_run(run)
        return False
    run.inputs.update(cache_inputs(run.root, choice))
    run.inputs.update(source_inputs(run.root, choice, run.context))
    run.spec = operation_spec(run.context.job_id, choice, choice.device, "fit", component, run.inputs)
    run.log.write(step=FINDING)
    return True


def fit_worker(run: DetectRun) -> bool:
    """Run the worker and read the boxes it wrote.

    Args:
        run: the state; it gets the outcome, the result and the boxes.

    Returns:
        False when the job was cancelled or the worker did not train (the run is then cancelled).

    Raises:
        AppError: if the worker failed or wrote a file the core refuses.
    """
    try:
        outcome = run_worker(run.python, run.spec, run.folder, run.context, run.limits, run.log)
        run.outcome, run.result = outcome, outcome.result
        if outcome.cancelled or not run.result.get("trained"):
            cancel_run(run)
            return False
        run.out = run.folder / "out"
        classes, images, pid = run.support.classes, run.images, run.project_id
        run.checked = predicted(run.out, VALIDATION_FILE, classes, images, pid, run.split.validation)
        run.held_out = predicted(run.out, SUPPORT_FILE, classes, images, pid, run.split.train)
        run.boxes = predicted(run.out, BOXES_FILE, classes, images, pid, [*run.targets, *run.checks])
    except AppError as error:
        run.log.write(state="failed", finished=utc_now(), error=error.code, error_params=error.public_params)
        raise
    finally:
        keep_sam_cache(run.root, run.choice, list(run.by_image))
        keep_source_cache(run.root, run.project_dir, run.choice)
    return True


def calibrate_levels(run: DetectRun) -> None:
    """Tune the choice, clean the boxes and calibrate the score from which a box is Likely.

    Args:
        run: the state; it gets the boxes after NMS, the threshold and its calibration.
    """
    tuned = run.result.get("tuned")
    if isinstance(tuned, dict):
        run.choice = replace(
            run.choice, tuned={key: tuned[key] for key in ("score_threshold", "nms_iou") if key in tuned}
        )
    choice = run.choice
    run.nms = {image_id: clean_boxes(found, 0.0, choice.nms_iou) for image_id, found in run.boxes.items()}
    run.to_recheck = {image_id: run.nms.pop(image_id) for image_id in run.checks if image_id in run.nms}
    outcomes = calibration_outcomes(
        validation_outcomes(run.validation, clean_all(run.checked, choice)),
        validation_outcomes(run.trained_on, clean_all(run.held_out, choice)),
    )
    run.threshold, run.calibration = score_calibration(*outcomes)
    if run.calibration["status"] != LIKELY_OK:  # what is missing, as a hint for the screen
        counted = sum(1 for line in [*run.trained_on, *run.validation] if line["complete"] or line["absent"])
        run.calibration["more_images"] = missing_images(*outcomes, counted)
        run.calibration["wrong_too_often"] = wrong_too_often(*outcomes)
        run.calibration["images_left"] = len(run.targets)  # the images that can still be labelled


def measure_version(run: DetectRun) -> None:
    """Reserve the number of the version, make its answers and measure it on the reference.

    Args:
        run: the state; it gets the number, the answers, the measure and the boxes it scored.
    """
    choice = run.choice
    run.number = reserve_number(run.project_dir, run.context.job_id)
    job = run.context.job_id
    run.answers = answers_from(run.nms, choice, run.threshold, run.number, job)
    run.rechecked = answers_from(run.to_recheck, choice, run.threshold, run.number, job)
    run.log.write(step=MEASURING)
    announce(run.context, MEASURE)
    run.measured, run.scored = measure_reference(
        run.labels,
        run.project_id,
        run.annotation_type,
        run.entries,
        run.nms,
        run.groups,
        choice.score_threshold,
        list(run.by_image),
        classes=list(run.support.classes),
    )


def write_version(run: DetectRun) -> JsonObject:
    """Write the artefact, the answers, the boxes its measure scored, the order, the card and the suggestions.

    Args:
        run: the state.

    Returns:
        The result of the job.
    """
    run.log.write(step=WRITING)
    announce(run.context, WRITE)
    run.target = version_dir(run.project_dir, run.number) / WEIGHTS_FOLDER
    shutil.move(str(run.out / WEIGHTS_FOLDER), str(run.target))
    run.files = sorted(path for path in run.target.rglob("*") if path.is_file())
    write_answers(run.project_dir, run.number, run.answers)
    write_measured_boxes(run.project_dir, run.number, run.scored)
    regions = cache_inputs(run.root, run.choice).get("cache")
    if regions:  # a family by example: the most useful order of Label, from the regions it cached
        order = box_order(Path(str(regions)), run.targets, list(run.by_image), run.entries, run.groups)
        write_order(run.project_dir, run.number, order)
    run.levels = level_counts(run.answers, run.entries, "boxes")
    card = detect_card(run)
    card["lineage"] = version_lineage(run.python, run.choice.parts)
    write_card(run.project_dir, run.number, card, list(run.by_image), check_ids(run.entries), run.entries)
    if writes_suggestions(run.project_dir, run.annotation_type, run.number):  # the live loop: no current one
        announce(run.context, SUGGEST)
        pairs = iter(run.answers.items())
        run.labels.suggest_boxes_many(run.project_id, pairs, annotation_type=run.annotation_type)
        again = iter(run.rechecked.items())
        run.labels.suggest_checks_many(run.project_id, again, annotation_type=run.annotation_type)
        run.labels.link_suggestion_tracks(run.project_id, annotation_type=run.annotation_type)
    shutil.rmtree(run.folder, ignore_errors=True)
    run.log.write(state="done", finished=utc_now(), model=run.number)
    return detect_result(run, card)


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
        origin: ``train`` (a person asked) or ``auto``
            (``ml/learning/auto_learn.py``); it goes in the run log.

    Returns:
        ``{cancelled, model, type, family, variant, counts, measure, levels, checked, seconds}``; only
        ``cancelled`` after a cancel. ``checked`` is ``{images, found}``: the images marked as having no
        object that the version looked at, and those where it found a box that contradicts the mark.

    Raises:
        NotEnoughExamples: if no class has enough boxes when the job starts.
    """
    run = DetectRun(
        images, labels, python, project_id, annotation_type, choice, limits, context, consent, origin
    )
    read_examples(run)
    write_inputs(run)
    if not make_spec(run) or not fit_worker(run):
        return {"cancelled": True}
    calibrate_levels(run)
    measure_version(run)
    return write_version(run)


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
        origin: ``train`` (a person asked, the default) or ``auto``
            (``ml/learning/auto_learn.py``): the job and its run say so.

    Returns:
        The queued ``ml_train`` job, or the same training (same settings) already waiting or running.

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
