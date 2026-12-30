"""Measuring a detection version on the reference images, and the errors of one image.

A training predicts every image nobody labelled anyway, for its suggestions, so its measure picks the frozen
subset of a large reference among the images that were answered. Measure again predicts only to measure, so it
chooses the subset first (``choose_reference``, the same pick as the errors view), asks the worker for those
images alone and measures them as they are (``measure_reference`` with ``subset``).

A reference image in the near-duplicate group of an example of the version is never measured
(``groups.kept_apart``), neither in the measure nor in the errors view; the measure counts it in
``similar_to_example``.
"""

import shutil
from collections.abc import Collection, Mapping, Sequence
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import NamedTuple

from continuous_learning.core.errors_ml import (
    ModelNotPredictable,
)
from continuous_learning.core.job import Job
from continuous_learning.core.job_entry import JobContext
from continuous_learning.core.phases import MEASURE as MEASURE_PHASE
from continuous_learning.core.phases import announce
from continuous_learning.core.restart import Resume
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.storage import JsonObject, utc_now
from continuous_learning.data.groups import kept_apart, load_groups
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.classes.filters import ensure_box_type
from continuous_learning.labeling.classes.label_index import LabelEntry
from continuous_learning.labeling.classes.review import UNCERTAIN
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.catalog.components import Components, variant_parts
from continuous_learning.ml.catalog.families import (
    Families,
    check_ready,
    runnable_kinds,
)
from continuous_learning.ml.core.finetune_data import items_of, open_entries
from continuous_learning.ml.core.operation import operation_spec, run_operation
from continuous_learning.ml.core.runner import Limits
from continuous_learning.ml.core.train_run import MEASURE
from continuous_learning.ml.detection.box_errors import errors_page
from continuous_learning.ml.detection.box_matching import Detection, ImageBoxes, Reference, reference_from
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
    require_consent_to_run,
)
from continuous_learning.ml.detection.inputs import (
    attach_source,
    cache_inputs,
    keep_source_cache,
    source_inputs,
)
from continuous_learning.ml.detection.measured_boxes import scored_boxes, write_measured_boxes
from continuous_learning.ml.detection.state import answers_from, predicted
from continuous_learning.ml.envs.devices import AUTO, DeviceProbe, resolve_device
from continuous_learning.ml.measure.boxes import (
    REFERENCE,
    SUBSET_CAP,
    Subset,
    choose_subset,
    evaluation_subset,
    measure_boxes,
)
from continuous_learning.ml.measure.measure import SEED
from continuous_learning.ml.versions.models import (
    check_ids,
    read_support,
    require_model_files,
    version_card,
    version_dir,
    write_measure,
)
from continuous_learning.ml.versions.versions import (
    read_answers,
    write_answers,
)
from continuous_learning.projects.evaluate_options import read_leave_out_difficult
from continuous_learning.projects.project_models import require_type

RESUME_MEASURE = "detection.measure"  # how ``submit_measure`` is named in the ``Resume`` of its job


class ReferenceMeasure(NamedTuple):
    """A measure of boxes on the reference and the boxes it scored.

    Attributes:
        summary: the numbers, for the card (see ``measure_reference``).
        boxes: image id to the boxes it scored (``measured_boxes.scored_boxes``), which By group and Compare
            read.
    """

    summary: JsonObject
    boxes: dict[str, JsonObject]


def reference_truth(
    labels: Labels,
    project_id: str,
    annotation_type: str,
    entries: Mapping[str, LabelEntry | None],
    only: Sequence[str] | None = None,
    leave_out_difficult: bool = False,
) -> list[ImageBoxes]:
    """Read the reference boxes of the images still in the evaluation, without predictions or group.

    Args:
        labels: the label store.
        project_id: the project.
        annotation_type: the annotation type of boxes.
        entries: image id to label index entry.
        only: when given, only these images are read (the others are left out).
        leave_out_difficult: mark the boxes flagged difficult as left out of the measure.

    Returns:
        One item per reference image, in the order of ``entries`` (no box when its label file has none).
    """
    wanted = None if only is None else set(only)
    found: list[ImageBoxes] = []
    for image_id, entry in entries.items():
        if entry is None or not entry.in_evaluation or entry.reference is None:
            continue
        if wanted is not None and image_id not in wanted:
            continue
        reference = labels.get(project_id, image_id, annotation_type=annotation_type).reference
        truth = (
            []
            if reference is None
            else [reference_from(item, leave_out_difficult) for item in reference.objects]
        )
        found.append(ImageBoxes(image_id, truth, [], None, reference is not None and reference.complete))
    return found


def choose_reference(
    labels: Labels,
    project_id: str,
    annotation_type: str,
    entries: Mapping[str, LabelEntry | None],
    examples: Collection[str],
    groups: Mapping[str, str],
) -> Subset:
    """Choose the reference images a version is measured on, before it predicts them.

    The images nearly the same as an example of the version are left out first (``groups.kept_apart``). A
    large reference is cut to the frozen, stratified subset of ``SUBSET_CAP`` images, which depends only on
    their ids and classes: a job that resumes chooses the same images, and the errors view
    (``reference_boxes``) makes the same pick.

    Args:
        labels: the label store.
        project_id: the project.
        annotation_type: the annotation type of boxes.
        entries: image id to label index entry.
        examples: the images the version learned from.
        groups: image id to near-duplicate group.

    Returns:
        The chosen images, how many reference images they were chosen from and the cap.
    """
    kept, _ = kept_apart(entries, examples, groups)
    return choose_subset(reference_truth(labels, project_id, annotation_type, kept), SUBSET_CAP, SEED)


def measure_reference(
    labels: Labels,
    project_id: str,
    annotation_type: str,
    entries: Mapping[str, LabelEntry | None],
    boxes: Mapping[str, Sequence[PredictedBox]],
    groups: Mapping[str, str],
    score_threshold: float,
    examples: Collection[str],
    subset: Subset | None = None,
    classes: Sequence[str] = (),
) -> ReferenceMeasure:
    """Measure the predicted boxes on the reference boxes of the images still in the evaluation.

    Args:
        labels: the label store.
        project_id: the project.
        annotation_type: the annotation type of boxes.
        entries: image id to label index entry.
        boxes: image id to its boxes after NMS, before the score threshold.
        groups: image id to near-duplicate group.
        score_threshold: the score of recall and precision.
        examples: the images the version learned from: a reference image in the near-duplicate group of one
            is left out (``groups.kept_apart``).
        subset: the images ``choose_reference`` chose before they were predicted: only they are measured,
            without choosing again, and the measure records the number they were chosen from. None measures
            the subset of the reference images that have an answer.
        classes: the classes the version learned (a class with no reference box is listed at 0).

    Returns:
        The summary of ``measure_boxes`` with ``without_answer``: reference images the worker did not answer,
        and ``similar_to_example``: reference images left out as nearly the same as an example; and the boxes
        of the measured images it scored.
    """
    kept, left_out = kept_apart(entries, examples, groups)
    leave_out = read_leave_out_difficult(labels.projects.path_of(project_id), annotation_type)
    references = reference_truth(
        labels, project_id, annotation_type, kept, None if subset is None else subset.ids, leave_out
    )
    evaluated = [
        replace(
            image,
            predictions=[Detection(item.class_id, item.bbox, item.score) for item in boxes[image.image_id]],
            group=groups.get(image.image_id),
        )
        for image in references
        if image.image_id in boxes
    ]
    cap, total = (SUBSET_CAP, None) if subset is None else (subset.cap, subset.total)
    measured = measure_boxes(evaluated, REFERENCE, score_threshold, cap, chosen_from=total, classes=classes)
    summary = {
        **measured.summary,
        "leave_out_difficult": leave_out,
        "without_answer": len(references) - len(evaluated),
        "similar_to_example": left_out,
    }
    return ReferenceMeasure(summary, scored_boxes(evaluated, measured.images))


def reference_boxes(
    labels: Labels,
    project_id: str,
    annotation_type: str,
    answers: Mapping[str, JsonObject],
    groups: Mapping[str, str],
    examples: Collection[str],
) -> tuple[list[ImageBoxes], dict[str, list[str]]]:
    """Pair the reference boxes of the images still in the evaluation with the answers of a version.

    Args:
        labels: the label store.
        project_id: the project.
        annotation_type: the annotation type of boxes.
        answers: image id to the answer of the version (its boxes at or above the saved score, with level).
        groups: image id to near-duplicate group.
        examples: the images the version learned from: the ones nearly the same are left out, as in the
            measure.

    Returns:
        (The difficult boxes are left out when the project says so, as in the measure.)
        The frozen subset of the evaluation (the same images the measure used, when they are still there) and,
        per image, the level of each predicted box in order.
    """
    evaluated: list[ImageBoxes] = []
    levels: dict[str, list[str]] = {}
    kept, _ = kept_apart(open_entries(labels, project_id, annotation_type), examples, groups)
    leave_out = read_leave_out_difficult(labels.projects.path_of(project_id), annotation_type)
    for image_id, entry in kept.items():
        if entry is None or not entry.in_evaluation or entry.reference is None:
            continue
        reference = labels.get(project_id, image_id, annotation_type=annotation_type).reference
        if reference is None:
            continue
        boxes = list(answers.get(image_id, {}).get("boxes", []))
        truth = [reference_from(item, leave_out) for item in reference.objects]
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

    The images in the evaluation (some left it since it was made, some came) are cut to the frozen subset of
    the measure before the version predicts (``choose_reference``), so the worker predicts only the images
    that are measured; the measure is worked out as in the training and kept next to the card with the boxes
    it scored (``measured_boxes.py``, which By group and Compare read), and the answers of those images are
    refreshed so that the errors view, which shows the same images, agrees with the numbers. No label,
    suggestion or threshold changes.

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
    found_groups = load_groups(project_dir)
    groups = {} if found_groups is None else found_groups.by_image
    examples = read_support(project_dir, number) or []
    subset = choose_reference(labels, project_id, annotation_type, entries, examples, groups)
    targets = subset.ids
    inputs: JsonObject = {
        "classes": classes,
        "weights": str(weights),
        "predict": items_of(images, project_id, targets),
    }
    root = images.projects.workspace.root
    component = component_specs(root, choice, False, context, True)
    inputs.update(cache_inputs(root, choice))
    inputs.update(source_inputs(root, choice, context))
    spec = operation_spec(context.job_id, choice, choice.device, "predict", component, inputs)
    folder = run_operation(
        python, root, spec, context, limits, partial(keep_source_cache, root, project_dir, choice)
    )
    if folder is None:
        return {"cancelled": True, "model": number}
    boxes = predicted(folder / "out", BOXES_FILE, classes, images, project_id, targets)
    shutil.rmtree(folder, ignore_errors=True)
    announce(context, MEASURE_PHASE)
    nms = {image_id: clean_boxes(found, 0.0, choice.nms_iou) for image_id, found in boxes.items()}
    measured = measure_reference(
        labels,
        project_id,
        annotation_type,
        entries,
        nms,
        groups,
        choice.score_threshold,
        examples,
        subset,
        classes,
    )
    likely = card.get("levels", {}).get("likely_from")
    fresh = answers_from(
        nms, choice, float("inf") if likely is None else float(likely), number, context.job_id
    )
    write_answers(project_dir, number, {**(read_answers(project_dir, number) or {}), **fresh})
    write_measured_boxes(project_dir, number, measured.boxes)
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
        The queued ``ml_measure`` job, or the same measure already waiting or running.

    Raises:
        ProjectNotFound: if the project does not exist.
        TypeNotFound: if the project does not have the annotation type.
        TypeNotAvailable: if the label of the annotation type is not a set of boxes.
        ModelNotFound: if the version does not exist.
        ModelNotPredictable: if the version was not made by a detector that predicts in a worker.
        ModelFilesMissing: if the version misses a file of its model (an archive imported without them).
        FamilyNotFound: if its family is no longer in the catalogue.
        WeightsConsentRequired: if the weights of a component of the version are no longer downloaded.
    """
    require_type(images.projects.get(project_id), annotation_type)
    ensure_box_type(annotation_type)
    project_dir = images.projects.path_of(project_id)
    card = version_card(project_dir, annotation_type, model)
    family = families.get(str(card["family"]))
    if not is_detector(family) or not card.get("artefact", {}).get("files"):
        raise ModelNotPredictable(model)
    require_model_files(project_dir, card)
    probe = devices.get()
    resolved = resolve_device(device, probe, runnable_kinds(family))
    check_ready(family, probe, resolved)
    variant = next(
        (item for item in family.variants if item["id"] == card["variant"]), {"id": card["variant"]}
    )
    parts = variant_parts(components or Components(), variant) if family.components else ()
    require_consent_to_run(scheduler.workspace.root, family, parts)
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
    return scheduler.submit_once(MEASURE, run, project_id, params, lane=resolved, resume=resume)
