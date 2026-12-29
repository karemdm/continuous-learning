"""Answer the images added after an anomaly version with the bank it kept, without a new version.

An anomaly version keeps its bank (``bank.npz``), its threshold and its levels (``card.levels``) and the
answers it gave when it learned. ``ml_predict`` on the current version has the worker score, against that
bank, the images nobody labelled that the version has not answered (never one kept to measure), as the
learning scored its own: each gets the side and the level of the stored levels, and its score map is kept
with the version. The answers are added to the version and, while it is current, written as suggestions.
The examples, the threshold, the levels and the measure of the version do not change. With several defect
classes the defect images the version learned from are scored too, only to find the class of the nearest one.
"""

from functools import partial
from pathlib import Path

import numpy as np

from continuous_learning.core.job import Job
from continuous_learning.core.job_entry import JobContext
from continuous_learning.core.phases import SUGGEST, announce, download_progress
from continuous_learning.core.restart import Resume
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.storage import JsonObject
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.classes.review import LIKELY, UNCERTAIN, shown_level_counts, side_rejections
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.anomaly.anomaly import Levels
from continuous_learning.ml.anomaly.choice import AnomalyChoice, choose, component_spec
from continuous_learning.ml.anomaly.learn import worker_op
from continuous_learning.ml.anomaly.learn_state import normal_class
from continuous_learning.ml.anomaly.scores import (
    OUT,
    defect_class_of,
    guess_of,
    keep_maps,
    nearest_defects,
    read_scores,
    read_vectors,
)
from continuous_learning.ml.catalog.components import Components
from continuous_learning.ml.catalog.families import Families
from continuous_learning.ml.catalog.weights import ensure_weights, require_consent_all
from continuous_learning.ml.core.finetune_data import items_of, open_entries, unlabelled
from continuous_learning.ml.core.resume import drop_run
from continuous_learning.ml.core.review_counts import held_back
from continuous_learning.ml.core.run_folder import run_dir
from continuous_learning.ml.core.runner import Limits
from continuous_learning.ml.core.train_run import PREDICT
from continuous_learning.ml.envs.devices import DeviceProbe
from continuous_learning.ml.versions.models import read_support, version_dir
from continuous_learning.ml.versions.versions import read_answers, write_answers, writes_suggestions
from continuous_learning.ml.workers._common import BANK_FILE, VECTORS_FILE

BANK = "bank"  # the artefact kind of an anomaly version: the patch bank of its Normal images


def score_new(
    images: Images,
    python: Path,
    project_id: str,
    choice: AnomalyChoice,
    asked: tuple[list[str], Path],
    limits: Limits | None,
    context: JobContext,
) -> tuple[dict[str, float], dict[str, np.ndarray]] | None:
    """Have the worker score some images against the bank of a version, in a run folder removed after.

    Args:
        images: the image store.
        python: the ML Python.
        project_id: the project.
        choice: the family, variant, backbone, device and parameters of the version.
        asked: the images to score and the version folder (its bank; the maps of the images go there).
        limits: the watchdog times.
        context: the job context.

    Returns:
        The score and the global embedding of each image the worker scored, or None when the job was
        cancelled.
    """
    ids, target = asked
    root = images.projects.workspace.root
    fetch = partial(
        ensure_weights, root, consent=False, progress=download_progress(context), cancelled=context.cancelled
    )
    weights = fetch(choice.component, choice.component_variant)
    extras = {extra.id: fetch(extra, variant) for extra, variant in choice.extras}
    component = component_spec(weights, choice, {key: path for key, path in extras.items() if path})
    folder = run_dir(root, context.job_id)
    try:
        inputs: JsonObject = {"images": items_of(images, project_id, ids), "bank": str(target / BANK_FILE)}
        if worker_op(python, choice, "predict", component, inputs, folder, context, limits) is None:
            return None
        scores = read_scores(folder / OUT, "image_scores.npy", "ids.json")
        keep_maps(folder / OUT, target, list(scores))
        return scores, read_vectors(folder / OUT, VECTORS_FILE, list(scores))
    finally:
        drop_run(folder, context)  # kept when the job stops to go on later


def run_anomaly_predict(
    images: Images,
    labels: Labels,
    python: Path,
    project_id: str,
    annotation_type: str,
    card: JsonObject,
    choice: AnomalyChoice,
    limits: Limits | None,
    context: JobContext,
) -> JsonObject:
    """Answer the open images an anomaly version has not answered (the function the scheduler calls).

    Args:
        images: the image store.
        labels: the label store.
        python: the ML Python.
        project_id: the project.
        annotation_type: the annotation type.
        card: the card of the version.
        choice: the family, variant, backbone, device and parameters of the version.
        limits: the watchdog times.
        context: the job context.

    Returns:
        ``{cancelled, model, predicted, suggested, levels, current}``; ``predicted`` counts the new answers,
        ``suggested`` is 0 when another version became current meanwhile.
    """
    project_dir = images.projects.path_of(project_id)
    number = int(card["number"])
    project = images.projects.get(project_id)
    normal = normal_class(project, annotation_type)
    defect_classes = [item.id for item in project.classes_of(annotation_type) if not item.reserved]
    entries = open_entries(labels, project_id, annotation_type)
    answered = read_answers(project_dir, number) or {}
    todo = [i for i in unlabelled(entries) if i not in answered and not held_back(entries.get(i))]
    learned = set(read_support(project_dir, number) or [])
    support = labels.support(project_id, annotation_type=annotation_type)
    defects = {i: c for i, c in support.items() if i in learned and c != normal}
    many = len(defect_classes) > 1
    scored = (
        score_new(
            images,
            python,
            project_id,
            choice,
            ([*todo, *(defects if many else [])], version_dir(project_dir, number)),
            limits,
            context,
        )
        if todo
        else ({}, {})
    )
    if scored is None:
        return {"cancelled": True}
    scores, vectors = scored
    asked = [image_id for image_id in todo if image_id in scores]
    nearest = nearest_defects(vectors, asked, defects) if many else {}
    levels = Levels.from_json(card["levels"])
    answers = {
        image_id: guess_of(
            scores[image_id],
            levels,
            normal,
            defect_class_of(image_id, defect_classes, nearest),
            number,
            context.job_id,
        )
        for image_id in ([] if levels.threshold.value is None else asked)
    }
    if answers:
        write_answers(project_dir, number, {**answered, **answers})
    current = writes_suggestions(project_dir, annotation_type, number)
    written = 0
    if current and answers:
        announce(context, SUGGEST)
        written = labels.suggest_many(project_id, iter(answers.items()), annotation_type=annotation_type)
    rejected = {
        image_id: side_rejections(entry.rejected, defect_classes)
        for image_id, entry in entries.items()
        if entry is not None and entry.rejected
    }
    counts = shown_level_counts(answers, rejected)
    return {
        "cancelled": False,
        "model": number,
        "predicted": len(answers),
        "suggested": written,
        "levels": {level: counts.get(level, 0) for level in (LIKELY, UNCERTAIN)},
        "current": current,
    }


def submit_anomaly_predict(
    scheduler: Scheduler,
    images: Images,
    labels: Labels,
    stores: tuple[Families, Components, DeviceProbe],
    project_id: str,
    annotation_type: str,
    card: JsonObject,
    device: str,
    limits: Limits | None,
    resume: Resume,
) -> Job:
    """Queue the answers of an anomaly version for the images added after it, on the lane of its device.

    Args:
        scheduler: the job queue.
        images: the image store.
        labels: the label store.
        stores: the family catalogue, the component catalogue and the device probe.
        project_id: the project.
        annotation_type: the annotation type.
        card: the card of the version (it must be the current one).
        device: ``auto`` or a device id.
        limits: the watchdog times.
        resume: how the job is made again after a restart.

    Returns:
        The queued ``ml_predict`` job, or the same prediction already waiting or running.

    Raises:
        FamilyNotFound: if its family is no longer in the catalogue.
        FamilyNotTrainable: if it is no longer an anomaly family run by a worker.
        WeightsConsentRequired: if the weights of its network are no longer downloaded.
    """
    families, components, devices = stores
    choice = choose(
        families, devices, components, str(card["family"]), str(card["variant"]), device, dict(card["params"])
    )
    require_consent_all(
        scheduler.workspace.root, [(choice.component, choice.component_variant), *choice.extras], False
    )
    run = partial(
        run_anomaly_predict,
        images,
        labels,
        Path(devices.python),
        project_id,
        annotation_type,
        card,
        choice,
        limits,
    )
    params = {"type": annotation_type, "model": int(card["number"]), "family": choice.family.id}
    return scheduler.submit_once(
        PREDICT, run, project_id, {**params, "device": choice.device}, lane=choice.device, resume=resume
    )
