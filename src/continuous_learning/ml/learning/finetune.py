"""Fine-tuning jobs: ``ml_train`` makes a model version, ``ml_predict`` refreshes the current suggestions.

The family ``cls-finetune-timm`` (manifest in ``ml/families``; worker ``ml/workers/finetune.py``) runs in the
ML Python on the lane of its device; the server only prepares the data, follows the protocol and keeps the
results. NumPy only here.

**Train** (``submit_train``, then ``run_train`` on the device lane):

1. The weights of the variant's component are downloaded once, with consent, as for the embeddings.
2. **Data**: the examples are every label a person made, corrected or confirmed (``Labels.support``), never a
   reference label: each version trains on all of them (full replay, so nothing learned before is dropped).
   Classes with fewer than ``needs.min_per_class`` examples are left out and listed in the card.
3. **Split**: training and validation stratified by class and by near-duplicate group (``ml/core/split.py``),
   with the seed of the parameters.
4. **Worker**: trains, reports an ``epoch`` line per epoch (kept in the run log,
   ``ml/versions/versions.py``), keeps the best epoch by validation macro-F1, and scores the validation
   images and every image nobody labelled (the reference images among them).
5. **Levels**: *Likely* from the margin of the softmax, its threshold calibrated on the validation answers
   with the rule of the memory family (``heads.margin_calibration``: a Wilson lower bound of the precision,
   and no *Likely* with too few answers); every other answer is *Uncertain*.
6. **Version**: ``models/m<N>/`` gets the weights, the answers and the card (family, variant, parameters,
   data fingerprint, split, history per epoch, best epoch, validation metrics, the measure on the reference
   labels with intervals, timing). In the live loop (no current version) it writes its suggestions on the
   images nobody labelled, as every family does; with a current version a person makes it current first.

**Predict** (``submit_predict``): only the current version (``ml/versions/versions.py``) runs again on the
images nobody labelled and writes their suggestions; a cancel keeps what was there.
"""

import shutil
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any

from continuous_learning.core.download import DownloadCancelled
from continuous_learning.core.errors import AppError
from continuous_learning.core.errors_ml import (
    ModelNotCurrent,
    ModelNotPredictable,
    NotEnoughExamples,
)
from continuous_learning.core.job import Job
from continuous_learning.core.job_entry import JobContext
from continuous_learning.core.phases import MEASURE, SUGGEST, WRITE, announce, download_progress
from continuous_learning.core.restart import Resume
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.storage import JsonObject, utc_now
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.classes.filters import ensure_classifier_type
from continuous_learning.labeling.classes.review import LIKELY, UNCERTAIN, shown_level_counts
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.anomaly.predict import BANK, submit_anomaly_predict
from continuous_learning.ml.catalog.components import Components
from continuous_learning.ml.catalog.families import (
    Families,
    Family,
    check_ready,
    runnable_kinds,
)
from continuous_learning.ml.catalog.weights import ensure_weights, require_consent
from continuous_learning.ml.core.finetune_choice import (
    DEFAULT_FAMILY,
    FINETUNE,
    WEIGHTS_FILE,
    Choice,
    choose,
    component_spec,
    trainable_support,
    worker_spec,
)
from continuous_learning.ml.core.finetune_data import (
    calibrate_margin,
    guesses_from,
    items_of,
    measure_answers,
    open_entries,
    read_scores,
    rejected_by_image,
    train_inputs,
    unlabelled,
)
from continuous_learning.ml.core.operation import operation_spec, run_operation
from continuous_learning.ml.core.resume import drop_run
from continuous_learning.ml.core.review_counts import held_back
from continuous_learning.ml.core.run_folder import run_dir
from continuous_learning.ml.core.runner import Limits, run_worker
from continuous_learning.ml.core.split import split_support
from continuous_learning.ml.core.train_run import (
    PREDICT,
    TRAIN,
    TrainRun,
    load_groups_by_image,
    settings_text,
    start_log,
)
from continuous_learning.ml.embeddings.heads import MIN_CLASSES
from continuous_learning.ml.envs.devices import AUTO, DeviceProbe, resolve_device
from continuous_learning.ml.learning.finetune_card import train_card, train_result
from continuous_learning.ml.learning.memory_family import MEMORY
from continuous_learning.ml.learning.memory_predict import HEAD, submit_memory_predict
from continuous_learning.ml.measure.likely_target import finetune_level
from continuous_learning.ml.versions.lineage import version_lineage
from continuous_learning.ml.versions.models import (
    check_ids,
    reserve_number,
    version_card,
    version_dir,
    write_card,
)
from continuous_learning.ml.versions.versions import (
    TRAIN_ORIGIN,
    read_current,
    write_answers,
    writes_suggestions,
)
from continuous_learning.projects.project_models import CLASSIFICATION, require_type

RESUME_TRAIN = "classification.train"  # how ``submit_train`` and ``submit_predict`` are named in a ``Resume``
RESUME_PREDICT = "classification.predict"


@dataclass
class ClassifyRun(TrainRun[Choice, dict[str, str]]):
    """The state of a fine-tuning of classes: what the shared run keeps, and what only classes need.

    ``support`` maps each image a person labelled to its class.

    Attributes:
        left_out: the classes with too few examples, and how many each has.
        classes: the classes it learns, sorted.
        weights: the pretrained weights of the component, or None when it needs none.
        target: the weights file of the version.
        levels: how many answers are in each level.
        likely_level: the Likely level used and where it comes from (``ml/measure/likely_target.py``).
    """

    left_out: dict[str, int] = field(init=False)
    classes: list[str] = field(init=False)
    weights: Path | None = field(init=False)
    target: Path = field(init=False)
    levels: dict[str, int] = field(init=False)
    likely_level: JsonObject = field(init=False)


def read_examples(run: ClassifyRun) -> None:
    """Read the examples, leave out the classes with too few, split them and open the run log.

    Args:
        run: the state; it gets ``support``, ``left_out``, ``classes``, ``groups``, ``split`` and ``log``.

    Raises:
        NotEnoughExamples: if fewer than two classes have enough examples.
    """
    minimum = int(run.choice.family.needs.get("min_per_class", 1))
    found = run.labels.support(run.project_id, annotation_type=run.annotation_type)
    run.support, run.left_out = trainable_support(found, minimum)
    run.classes = sorted(set(run.support.values()))
    if len(run.classes) < MIN_CLASSES:
        raise NotEnoughExamples(len(run.classes), MIN_CLASSES, minimum)
    run.groups = load_groups_by_image(run.project_dir)
    params = run.choice.params
    run.split = split_support(run.support, run.groups, float(params["validation_share"]), int(params["seed"]))
    run.log = start_log(
        run.project_dir,
        run.context.job_id,
        run.annotation_type,
        run.choice,
        run.split.describe(run.support, run.groups),
        {"images": len(run.support)},
        {"origin": run.origin},
    )


def fetch_weights(run: ClassifyRun) -> bool:
    """Download the pretrained weights of the component once, with consent.

    Args:
        run: the state; it gets ``weights``.

    Returns:
        False when the person cancelled the download (the run log says so).
    """
    choice, context = run.choice, run.context
    try:
        run.weights = ensure_weights(
            run.root,
            choice.component,
            choice.component_variant,
            run.consent,
            download_progress(context),
            context.cancelled,
        )
    except DownloadCancelled:
        run.log.write(state="cancelled", finished=utc_now())
        return False
    return True


def fit_worker(run: ClassifyRun) -> bool:
    """Write the inputs of the worker, run it and keep what it answered.

    Args:
        run: the state; it gets ``entries``, ``inputs``, ``spec``, ``folder``, ``outcome``, ``result`` and
            ``out``.

    Returns:
        False when the worker was cancelled or did not train (the run log says so).

    Raises:
        AppError: if the worker failed (the run log says so).
    """
    choice = run.choice
    run.entries = open_entries(run.labels, run.project_id, run.annotation_type)
    run.inputs = train_inputs(run.images, run.project_id, run.classes, run.split, run.support, run.entries)
    component = component_spec(choice, run.weights)
    run.spec = operation_spec(run.context.job_id, choice, choice.device, "fit", component, run.inputs)
    run.folder = run_dir(run.root, run.context.job_id)
    try:
        run.outcome = run_worker(run.python, run.spec, run.folder, run.context, run.limits, run.log)
    except AppError as error:
        run.log.write(state="failed", finished=utc_now(), error=error.code, error_params=error.public_params)
        raise
    run.result = run.outcome.result
    if run.outcome.cancelled or not run.result.get("trained"):
        drop_run(run.folder, run.context)
        if not run.context.resumes_later():  # the run log stays running for the job that goes on
            run.log.write(state="cancelled", finished=utc_now())
        return False
    run.out = run.folder / "out"
    return True


def measure_version(run: ClassifyRun) -> None:
    """Calibrate the levels on the validation answers, then answer and measure on the reference.

    Args:
        run: the state; it gets ``threshold`` (the level of the target chosen last when it reaches one),
            ``calibration``, ``number``, ``answers``, ``likely_level`` and ``measured``.
    """
    announce(run.context, MEASURE)
    run.threshold, run.calibration = calibrate_margin(run.out, run.classes, run.support)
    ids, scores = read_scores(run.out, "scores", len(run.classes))
    run.number = reserve_number(run.project_dir, run.context.job_id)
    run.answers = guesses_from(ids, scores, run.classes, run.threshold, run.number, run.context.job_id)
    run.threshold, run.likely_level = finetune_level(
        run.project_dir,
        run.annotation_type,
        run.answers,
        run.threshold,
        run.entries,
        run.groups,
        list(run.support),
    )
    run.measured = measure_answers(run.answers, run.entries, run.groups, list(run.support), run.classes)


def write_version(run: ClassifyRun) -> JsonObject:
    """Write the weights, the answers, the card and (in the live loop) the suggestions, and close the run log.

    Args:
        run: the state, after the version was measured; it gets ``target`` and ``levels``.

    Returns:
        The result of the job (``train_result``).
    """
    announce(run.context, WRITE)
    run.target = version_dir(run.project_dir, run.number) / WEIGHTS_FILE
    run.target.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(run.out / WEIGHTS_FILE), str(run.target))
    write_answers(run.project_dir, run.number, run.answers)
    # the suggestions Label shows: without the images kept to measure, as a card learned from examples
    shown = {key: guess for key, guess in run.answers.items() if not held_back(run.entries.get(key))}
    run.levels = shown_level_counts(shown, rejected_by_image(run.entries))
    card = train_card(
        annotation_type=run.annotation_type,
        choice=run.choice,
        job_id=run.context.job_id,
        started=run.started,
        support=run.support,
        left_out=run.left_out,
        classes=run.classes,
        split=run.split,
        groups=run.groups,
        result=run.result,
        python=run.outcome.hello.get("python"),
        threshold=run.threshold,
        calibration=run.calibration,
        likely_level=run.likely_level,
        answers=shown,
        levels=run.levels,
        measured=run.measured,
        target=run.target,
        warnings=run.outcome.warnings,
    )
    card["lineage"] = version_lineage(run.python, [(run.choice.component, run.choice.component_variant)])
    write_card(run.project_dir, run.number, card, list(run.support), check_ids(run.entries), run.entries)
    if writes_suggestions(run.project_dir, run.annotation_type, run.number):  # the live loop: no current one
        announce(run.context, SUGGEST)
        pairs = iter(run.answers.items())
        run.labels.suggest_many(run.project_id, pairs, annotation_type=run.annotation_type)
    shutil.rmtree(run.folder, ignore_errors=True)
    run.log.write(state="done", finished=utc_now(), model=run.number)
    return train_result(
        run.number, run.annotation_type, run.choice, run.result, run.measured, run.levels, card
    )


def run_train(
    images: Images,
    labels: Labels,
    python: Path,
    project_id: str,
    annotation_type: str,
    choice: Choice,
    limits: Limits | None,
    context: JobContext,
    consent: bool = False,
    origin: str = TRAIN_ORIGIN,
) -> JsonObject:
    """Run a training (the function the scheduler calls): one step after the other on one ``ClassifyRun``.

    Args:
        images: the image store.
        labels: the label store.
        python: the ML Python.
        project_id: the project.
        annotation_type: the annotation type.
        choice: the family, variant, device and parameters.
        limits: the watchdog times; None uses the defaults.
        context: the job context.
        consent: whether the person agreed to download the weights.
        origin: ``train`` (a person asked) or ``auto`` (it learned again on its own); it goes in the run log.

    Returns:
        ``{cancelled, model, type, family, variant, epochs_run, best_epoch, validation, measure, levels,
        seconds}``; only ``cancelled`` and ``history`` after a cancel.

    Raises:
        NotEnoughExamples: if fewer than two classes have enough examples when the job starts.
    """
    run = ClassifyRun(
        images, labels, python, project_id, annotation_type, choice, limits, context, consent, origin
    )
    read_examples(run)
    if not fetch_weights(run):
        return {"cancelled": True, "history": []}
    if not fit_worker(run):
        return {"cancelled": True, "history": run.log.history}
    measure_version(run)
    return write_version(run)


def submit_train(
    scheduler: Scheduler,
    images: Images,
    labels: Labels,
    families: Families,
    components: Components,
    devices: DeviceProbe,
    project_id: str,
    annotation_type: str = CLASSIFICATION,
    family_id: str = DEFAULT_FAMILY,
    variant_id: str | None = None,
    device: str = AUTO,
    params: dict[str, Any] | None = None,
    consent: bool = False,
    limits: Limits | None = None,
    origin: str = TRAIN_ORIGIN,
) -> Job:
    """Queue a fine-tuning of a project type on the lane of its device.

    Args:
        scheduler: the job queue.
        images: the image store.
        labels: the label store.
        families: the family catalogue.
        components: the component catalogue.
        devices: the device probe.
        project_id: the project.
        annotation_type: the annotation type (its label must be the class of the whole image).
        family_id: the family (``approach`` must be ``finetune``).
        variant_id: the variant, or None for the default of the device.
        device: ``auto`` or a device id.
        params: parameter values; the defaults of the device fill the rest.
        consent: whether the person agreed to download the pretrained weights.
        limits: the watchdog times; None uses the defaults.
        origin: ``train`` (a person asked, the default) or ``auto`` (``ml/learning/auto_learn.py``): the job
            and its run log say it.

    Returns:
        The queued ``ml_train`` job, or the same training (same settings) already waiting or running.

    Raises:
        ProjectNotFound: if the project does not exist.
        TypeNotFound: if the project does not have the annotation type.
        TypeNotAvailable: if the label of the annotation type is not the class of the whole image.
        NotEnoughExamples: if fewer than two classes have ``needs.min_per_class`` examples.
        WeightsConsentRequired: if the weights must be downloaded and ``consent`` is false.
    """
    require_type(images.projects.get(project_id), annotation_type)
    ensure_classifier_type(annotation_type)
    choice = choose(families, components, devices, family_id, variant_id, device, params or {})
    minimum = int(choice.family.needs.get("min_per_class", 1))
    support, _ = trainable_support(labels.support(project_id, annotation_type=annotation_type), minimum)
    ready = len(set(support.values()))
    if ready < MIN_CLASSES:
        raise NotEnoughExamples(ready, MIN_CLASSES, minimum)
    require_consent(scheduler.workspace.root, choice.component, choice.component_variant, consent)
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
        "epochs": int(choice.params.get("epochs", 0)),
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


def run_predict(
    images: Images,
    labels: Labels,
    python: Path,
    project_id: str,
    annotation_type: str,
    family: Family,
    card: JsonObject,
    device: str,
    component: JsonObject,
    limits: Limits | None,
    context: JobContext,
) -> JsonObject:
    """Run the prediction of the current version (the function the scheduler calls).

    Args:
        images: the image store.
        labels: the label store.
        python: the ML Python.
        project_id: the project.
        annotation_type: the annotation type.
        family: the family of the version.
        card: the card of the version.
        device: the device id.
        component: the network (``component_spec`` of the card's component).
        limits: the watchdog times.
        context: the job context.

    Returns:
        ``{cancelled, model, predicted, suggested, levels, current}``; ``suggested`` is 0 when another version
        became current meanwhile.
    """
    project_dir = images.projects.path_of(project_id)
    number = int(card["number"])
    classes = [str(name) for name in card["classes"]]
    entries = open_entries(labels, project_id, annotation_type)
    inputs: JsonObject = {
        "classes": classes,
        "weights": str(version_dir(project_dir, number) / WEIGHTS_FILE),
        "predict": items_of(images, project_id, unlabelled(entries)),
    }
    spec = worker_spec(
        context.job_id,
        family,
        str(card["variant"]),
        device,
        "predict",
        dict(card["params"]),
        component,
        inputs,
    )
    folder = run_operation(python, images.projects.workspace.root, spec, context, limits)
    if folder is None:
        return {"cancelled": True, "model": number}
    ids, scores = read_scores(folder / "out", "scores", len(classes))
    shutil.rmtree(folder, ignore_errors=True)
    threshold = card.get("head", {}).get("margin_threshold")
    answers = guesses_from(
        ids, scores, classes, float("inf") if threshold is None else float(threshold), number, context.job_id
    )
    current = writes_suggestions(project_dir, annotation_type, number)
    if current:
        announce(context, SUGGEST)
    written = (
        labels.suggest_many(project_id, iter(answers.items()), annotation_type=annotation_type)
        if current
        else 0
    )
    levels = shown_level_counts(answers, rejected_by_image(entries))
    return {
        "cancelled": False,
        "model": number,
        "predicted": len(answers),
        "suggested": written,
        "levels": {level: levels.get(level, 0) for level in (LIKELY, UNCERTAIN)},
        "current": current,
    }


def submit_predict(
    scheduler: Scheduler,
    images: Images,
    labels: Labels,
    families: Families,
    components: Components,
    devices: DeviceProbe,
    project_id: str,
    annotation_type: str = CLASSIFICATION,
    model: int | None = None,
    device: str = AUTO,
    limits: Limits | None = None,
    step: str | None = None,
) -> Job:
    """Queue the prediction of the current version: new suggestions for every image nobody labelled.

    Args:
        scheduler: the job queue.
        images: the image store.
        labels: the label store.
        families: the family catalogue.
        components: the component catalogue.
        devices: the device probe.
        project_id: the project.
        annotation_type: the annotation type.
        model: the version (it must be the current one); None takes the current one.
        device: ``auto`` or a device id.
        limits: the watchdog times.
        step: for the prediction of a version of examples made again after a restart or a cancel, the job
            it makes again (``submit_memory_predict``); None otherwise.

    Returns:
        The queued ``ml_predict`` job, or the same prediction already waiting or running.

    Raises:
        ProjectNotFound: if the project does not exist.
        TypeNotFound: if the project does not have the annotation type.
        ModelNotCurrent: if no version is current or another one is.
        ModelNotFound: if the version does not exist.
        ModelNotPredictable: if the version was neither fine-tuned, nor made from examples with a head, nor
            an anomaly version with a bank.
        FamilyNotFound: if its family is no longer in the catalogue.
        FamilyNotTrainable: if the family of an anomaly version no longer runs in a worker.
        WeightsConsentRequired: if the weights of an anomaly version are no longer downloaded.
    """
    require_type(images.projects.get(project_id), annotation_type)
    project_dir = images.projects.path_of(project_id)
    current = read_current(project_dir, annotation_type)
    number = current if model is None else model
    if number is None or number != current:
        raise ModelNotCurrent(0 if number is None else number, current)
    card = version_card(project_dir, annotation_type, number)
    if card.get("approach") == MEMORY and card["artefact"]["kind"] == HEAD:  # its head answers new images
        again = Resume(
            RESUME_PREDICT,
            {"project_id": project_id, "annotation_type": annotation_type, "model": number, "device": device},
        )
        return submit_memory_predict(
            scheduler,
            images,
            labels,
            components,
            devices,
            project_id,
            annotation_type,
            card,
            device,
            again,
            step,
        )
    if card.get("artefact", {}).get("kind") == BANK:  # an anomaly version scores new images against its bank
        stores = (families, components, devices)
        resume = Resume(
            RESUME_PREDICT,
            {"project_id": project_id, "annotation_type": annotation_type, "model": number, "device": device},
        )
        return submit_anomaly_predict(
            scheduler, images, labels, stores, project_id, annotation_type, card, device, limits, resume
        )
    if card.get("approach") != FINETUNE:
        raise ModelNotPredictable(number)
    family = families.get(str(card["family"]))
    probe = devices.get()
    resolved = resolve_device(device, probe, runnable_kinds(family))
    check_ready(family, probe, resolved)
    component, variant = components.find(f"{card['component']['id']}:{card['component']['variant']}")
    assert variant is not None
    choice = Choice(family, {"id": card["variant"]}, component, variant, resolved, dict(card["params"]))
    run: Callable[[JobContext], JsonObject] = partial(
        run_predict,
        images,
        labels,
        devices.python,
        project_id,
        annotation_type,
        family,
        card,
        resolved,
        component_spec(choice, None),
        limits,
    )
    params = {"type": annotation_type, "model": number, "family": family.id, "device": resolved}
    resume = Resume(
        RESUME_PREDICT,
        {"project_id": project_id, "annotation_type": annotation_type, "model": number, "device": resolved},
    )
    return scheduler.submit_once(PREDICT, run, project_id, params, lane=resolved, resume=resume)
