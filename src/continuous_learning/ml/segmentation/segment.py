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
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path
from typing import Any

from continuous_learning.core.errors import AppError
from continuous_learning.core.scheduler import Job, JobContext, Scheduler
from continuous_learning.core.storage import JsonObject
from continuous_learning.core.workspace import now_iso
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.classes.filters import ensure_shape_type
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.catalog.families import Families
from continuous_learning.ml.catalog.self_check import run_dir
from continuous_learning.ml.catalog.weights import require_consent_all
from continuous_learning.ml.detection.box_data import (
    VIEW_FILE,
    main_class,
    view_lines,
    write_view,
)
from continuous_learning.ml.detection.box_levels import (
    LEVEL_RULE,
    calibration_outcomes,
    score_calibration,
)
from continuous_learning.ml.detection.detect import licences_of
from continuous_learning.ml.detection.detect_choice import (
    DINO_ROLE,
    MATCHING,
    DetectChoice,
    choose,
    component_specs,
)
from continuous_learning.ml.detection.detect_inputs import cache_inputs, keep_sam_cache
from continuous_learning.ml.detection.detect_state import to_suggest
from continuous_learning.ml.detection.finetune import TRAIN, EpochLog
from continuous_learning.ml.detection.finetune_choice import FINETUNE, data_fingerprint, worker_spec
from continuous_learning.ml.detection.finetune_data import items_of, open_entries
from continuous_learning.ml.embeddings.heads import finite_or_none
from continuous_learning.ml.envs.devices import AUTO, DeviceProbe
from continuous_learning.ml.groups import load_groups
from continuous_learning.ml.patch_cache import enforce_ceiling, patch_cache_folder
from continuous_learning.ml.runner import Limits, run_worker
from continuous_learning.ml.segmentation.mask_data import (
    rasterise,
    rasterised,
)
from continuous_learning.ml.segmentation.mask_predictions import (
    DEFAULT_REGION_THRESHOLD,
)
from continuous_learning.ml.segmentation.region_baseline import baseline_summary
from continuous_learning.ml.segmentation.region_order import region_order
from continuous_learning.ml.segmentation.segment_derived import (
    BOXES_FILE,
    derives,
    read_source,
    write_boxes,
)
from continuous_learning.ml.segmentation.segment_measure import Reading as MeasureReading
from continuous_learning.ml.segmentation.segment_measure import (
    measure_reference,
    write_matches,
    write_views,
)
from continuous_learning.ml.segmentation.segment_state import (
    BASELINE_FOLDER,
    FINDING,
    MEASURING,
    READING,
    VALIDATION,
    WEIGHTS_FOLDER,
    WRITES_ORDER,
    WRITING,
    is_segmenter,
    level_counts,
    mask_support,
    measure_baseline,
    outcomes_of,
    reading_of,
    reviewable_images,
    write_answers_and_suggestions,
)
from continuous_learning.ml.split import Split, split_support
from continuous_learning.ml.versions.models import (
    reserve_number,
    version_dir,
    write_card,
)
from continuous_learning.ml.versions.versions import (
    FINETUNE_RUN,
    TRAIN_ORIGIN,
    write_answers,
    write_order,
    writes_suggestions,
)
from continuous_learning.projects.project_models import SEGMENTATION, require_type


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
