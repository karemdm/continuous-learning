"""Detection jobs: ``ml_train`` makes a version of an annotation type of boxes, ``ml_predict`` refreshes it.

A detection family (``produces: boxes``, docs/models/README.md 2.3) runs in the ML Python on the lane of its
device; the server prepares the data, follows the protocol and keeps the results. NumPy only here.

**Train** (``submit_train``, then ``run_train``):

1. **Data**: the dataset view of the type (``Labels.box_dataset``: the boxes a person drew, corrected or
   confirmed, ``complete`` and ``absent``, of the images marked complete only: an In progress image is left
   out; never a reference box or a guess), restricted to the classes with at least ``needs.min_per_class``
   boxes (``ml/detection/box_data.py``). Each version learns from all of it (full replay).
2. **Split**: training and validation by the main class of each image and by near-duplicate group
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
   ``ml/measure/measure_boxes.py`` (the boxes after NMS, before the score threshold; recall and precision at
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
   counts them (``checked``). An image with boxes and the ``complete`` mark is never predicted again.

**Predict** (``submit_predict``): the current version runs again on the images nobody labelled and writes
their suggestions; a cancel keeps what was there.
"""

import shutil
import time
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any

from continuous_learning.core.errors import AppError
from continuous_learning.core.errors_ml import (
    ModelNotFound,
)
from continuous_learning.core.scheduler import Job, JobContext, Scheduler
from continuous_learning.core.storage import JsonObject
from continuous_learning.core.workspace import now_iso
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.classes.filters import ensure_box_type
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.catalog.components import Components
from continuous_learning.ml.catalog.families import (
    Families,
    Family,
)
from continuous_learning.ml.catalog.self_check import run_dir
from continuous_learning.ml.catalog.weights import DownloadCancelled, require_consent_all
from continuous_learning.ml.core.groups import load_groups
from continuous_learning.ml.core.runner import Limits, run_worker
from continuous_learning.ml.core.split import split_support
from continuous_learning.ml.detection.box_data import (
    VIEW_FILE,
    main_class,
    view_lines,
    write_view,
)
from continuous_learning.ml.detection.box_levels import (
    LEVEL_RULE,
    calibration_outcomes,
    missing_images,
    score_calibration,
    validation_outcomes,
)
from continuous_learning.ml.detection.box_order import box_order
from continuous_learning.ml.detection.box_predictions import (
    BOXES_FILE,
    clean_boxes,
)
from continuous_learning.ml.detection.detect_choice import (
    DetectChoice,
    choose,
    component_specs,
)
from continuous_learning.ml.detection.detect_inputs import (
    attach_source,
    cache_inputs,
    keep_sam_cache,
    keep_source_cache,
    source_inputs,
)
from continuous_learning.ml.detection.detect_measure import measure_reference
from continuous_learning.ml.detection.detect_state import (
    answers_from,
    box_support,
    clean_all,
    found_checks,
    level_counts,
    predicted,
    reviewable_images,
    to_check,
    to_suggest,
)
from continuous_learning.ml.detection.finetune import TRAIN, EpochLog, version_card
from continuous_learning.ml.detection.finetune_choice import FINETUNE, data_fingerprint, worker_spec
from continuous_learning.ml.detection.finetune_data import items_of, open_entries
from continuous_learning.ml.embeddings.heads import LIKELY_OK, finite_or_none
from continuous_learning.ml.envs.devices import AUTO, DeviceProbe
from continuous_learning.ml.versions.models import (
    reserve_number,
    version_dir,
    write_card,
)
from continuous_learning.ml.versions.versions import (
    FINETUNE_RUN,
    TRAIN_ORIGIN,
    read_current,
    write_answers,
    write_order,
    writes_suggestions,
)
from continuous_learning.projects.project_models import DETECTION, require_type

VALIDATION_FILE = "validation.boxes.jsonl"


SUPPORT_FILE = (
    "support.boxes.jsonl"  # a family by example: the support boxes, each image scored without itself
)


WEIGHTS_FOLDER = "weights"


READING = "reading"  # the steps of a detection training, written in its run log as ``step``


FINDING = "finding"


MEASURING = "measuring"


WRITING = "writing"


STEPS = (READING, FINDING, MEASURING, WRITING)


VALIDATION_VIEW = "validation.jsonl"  # a family that trains: the boxes of the validation images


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
