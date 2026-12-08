"""Fine-tuning jobs: ``ml_train`` makes a model version, ``ml_predict`` refreshes the current suggestions.

The family ``cls-finetune-timm`` (manifest in ``ml/families``; worker ``ml/workers/finetune.py``) runs in the
ML Python on the lane of its device; the server only prepares the data, follows the protocol and keeps the
results. NumPy only here.

**Train** (``submit_train``, then ``run_train`` on the device lane):

1. The weights of the variant's component are downloaded once, with consent, as for the embeddings.
2. **Data**: the examples are every label a person made, corrected or confirmed (``Labels.support``), never a
   reference label: each version trains on all of them (full replay, so nothing learned before is dropped).
   Classes with fewer than ``needs.min_per_class`` examples are left out and listed in the card.
3. **Split**: training and validation stratified by class and by near-duplicate group (``ml/split.py``),
   with the seed of the parameters.
4. **Worker**: trains, reports an ``epoch`` line per epoch (kept in the run log, ``ml/versions.py``), keeps
   the best epoch by validation macro-F1, and scores the validation images and every image nobody labelled
   (the reference images among them).
5. **Levels**: *Likely* from the margin of the softmax, its threshold calibrated on the validation answers
   with the rule of the memory family (``heads.margin_calibration``: a Wilson lower bound of the precision,
   and no *Likely* with too few answers); every other answer is *Uncertain*.
6. **Version**: ``models/m<N>/`` gets the weights, the answers and the card (family, variant, parameters,
   data fingerprint, split, history per epoch, best epoch, validation metrics, the measure on the reference
   labels with intervals, timing). Suggestions are not written: a person makes a version current.

**Predict** (``submit_predict``): only the current version (``ml/versions.py``) runs again on the images
nobody labelled and writes their suggestions; a cancel keeps what was there.
"""

import hashlib
import json
import os
import shutil
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

from continuous_learning.core.errors import AppError
from continuous_learning.core.errors_ml import (
    FamilyNotTrainable,
    FamilyParamsInvalid,
    ModelNotCurrent,
    ModelNotFound,
    ModelNotPredictable,
    NotEnoughExamples,
)
from continuous_learning.core.errors_projects import DamagedFile
from continuous_learning.core.scheduler import Job, JobContext, Scheduler
from continuous_learning.core.storage import JsonObject
from continuous_learning.core.workspace import now_iso
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.classes.filters import ensure_classifier_type
from continuous_learning.labeling.classes.label_index import LabelEntry
from continuous_learning.labeling.classes.review import TOP_KEPT, shown_level_counts
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.catalog.components import Component, Components, Variant
from continuous_learning.ml.catalog.families import (
    Families,
    Family,
    check_ready,
    resolve_params,
    runnable_kinds,
)
from continuous_learning.ml.catalog.self_check import run_dir
from continuous_learning.ml.catalog.weights import DownloadCancelled, ensure_weights, require_consent
from continuous_learning.ml.embeddings.heads import (
    LIKELY,
    MIN_CLASSES,
    UNCERTAIN,
    finite_or_none,
    margin_calibration,
)
from continuous_learning.ml.envs.devices import AUTO, CPU, DeviceProbe, device_kind, resolve_device
from continuous_learning.ml.groups import load_groups
from continuous_learning.ml.measure.measure import measure
from continuous_learning.ml.models import read_card, reserve_number, version_dir, write_card
from continuous_learning.ml.protocol import EPOCH, PROTOCOL_VERSION, Message
from continuous_learning.ml.runner import Limits, run_worker
from continuous_learning.ml.split import split_support
from continuous_learning.ml.versions import (
    FINETUNE_RUN,
    RunLog,
    read_current,
    write_answers,
    writes_suggestions,
)
from continuous_learning.projects.project_models import CLASSIFICATION, require_type

TRAIN = "ml_train"
PREDICT = "ml_predict"
MEASURE = "ml_measure"
FINETUNE = "finetune"
DEFAULT_FAMILY = "cls-finetune-timm"
WEIGHTS_FILE = "weights/model.pt"
EVERYTHING = 10**9
LEVEL_RULE = "likely: softmax margin, threshold calibrated on the validation (heads.margin_calibration)"


@dataclass(frozen=True)
class Choice:
    """What a training runs: the family, its variant, the component behind it and the parameters.

    Attributes:
        family: the family.
        variant: the variant of the manifest.
        component: the component whose weights the variant starts from.
        component_variant: the variant of the component.
        device: the resolved device.
        params: the resolved parameters.
    """

    family: Family
    variant: dict[str, Any]
    component: Component
    component_variant: Variant
    device: str
    params: dict[str, Any]


def choose(
    families: Families,
    components: Components,
    devices: DeviceProbe,
    family_id: str,
    variant_id: str | None,
    device: str,
    params: dict[str, Any],
) -> Choice:
    """Resolve the family, variant, device and parameters of a training, refusing what cannot run.

    Args:
        families: the family catalogue.
        components: the component catalogue.
        devices: the device probe.
        family_id: the family.
        variant_id: the variant, or None for the default of the device kind.
        device: ``auto`` or a device id.
        params: the parameter values given.

    Returns:
        The choice.

    Raises:
        FamilyNotFound: if the family does not exist.
        FamilyNotTrainable: if it does not fine-tune.
        DeviceUnavailable: if the device was not detected.
        MlPythonUnavailable: if the ML Python does not answer.
        FamilyNotInstalled: if a module is missing.
        FamilyDeviceNotSupported: if the family does not run on the device.
        FamilyParamsInvalid: if a parameter, the variant or the image size is not allowed.
        ComponentNotFound: if the variant names an unknown component.
    """
    family = families.get(family_id)
    if family.approach != FINETUNE:
        raise FamilyNotTrainable(family.id)
    probe = devices.get()
    resolved = resolve_device(device, probe, runnable_kinds(family))
    check_ready(family, probe, resolved)
    kind = device_kind(resolved)
    values = resolve_params(family, params, kind)
    if variant_id is None:
        variant = next((item for item in family.variants if kind in item.get("default_for", [])), None)
        variant = variant or family.variants[0]
    else:
        variant = next((item for item in family.variants if item["id"] == variant_id), {})
        if not variant:
            raise FamilyParamsInvalid(family.id, "variant")
    component, component_variant = components.find(str(variant.get("component_variant", "")))
    if component_variant is None:
        raise FamilyParamsInvalid(family.id, "variant")
    try:
        component.size_of(int(values.get("image_size", component.preprocessing["size"])))
    except ValueError as error:
        raise FamilyParamsInvalid(family.id, "image_size") from error
    return Choice(family, variant, component, component_variant, resolved, values)


def trainable_support(support: dict[str, str], minimum: int) -> tuple[dict[str, str], dict[str, int]]:
    """Keep the examples of the classes that have enough of them.

    Args:
        support: image id to class id.
        minimum: the least examples a class needs.

    Returns:
        The examples kept and, for each class left out, its count.
    """
    counts = Counter(support.values())
    kept = {image_id: name for image_id, name in support.items() if counts[name] >= minimum}
    left_out = {name: count for name, count in sorted(counts.items()) if count < minimum}
    return kept, left_out


def data_fingerprint(family: str, variant: str, support: dict[str, str]) -> str:
    """Fingerprint the training data: the same examples and classes give the same text.

    Args:
        family: the family id.
        variant: the variant id.
        support: image id to class id.

    Returns:
        The first 16 hex digits of a SHA-256.
    """
    text = json.dumps([family, variant, sorted(support.items())], separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def open_entries(labels: Labels, project_id: str, annotation_type: str) -> dict[str, LabelEntry | None]:
    """Read the label index entry of every image of a type.

    Args:
        labels: the label store.
        project_id: the project.
        annotation_type: the annotation type.

    Returns:
        Image id to its entry (None for an image without a label file).
    """
    _, page = labels.list_images(project_id, "all", 0, EVERYTHING, annotation_type=annotation_type)
    return {record.id: entry for record, entry in page}


def unlabelled(entries: dict[str, LabelEntry | None]) -> list[str]:
    """List the images nobody labelled (the ones a model suggests for, the reference images among them).

    Args:
        entries: image id to label index entry.

    Returns:
        Their ids.
    """
    return [image_id for image_id, entry in entries.items() if entry is None or entry.class_id is None]


def items_of(
    images: Images, project_id: str, ids: list[str], support: dict[str, str] | None = None
) -> list[JsonObject]:
    """Describe images for a worker: id, path of the original and, for examples, the class.

    Args:
        images: the image store.
        project_id: the project.
        ids: the images.
        support: image id to class id, to add ``label``; None for images to predict.

    Returns:
        ``[{id, path}]`` or ``[{id, path, label}]``.
    """
    records = images.load(project_id)
    items: list[JsonObject] = []
    for image_id in ids:
        record = records.get(image_id)
        if record is None:
            continue
        item: JsonObject = {"id": image_id, "path": str(images.original_path(image_id, record.extension))}
        if support is not None:
            item["label"] = support[image_id]
        items.append(item)
    return items


def component_spec(choice: Choice, weights: Path | None) -> JsonObject:
    """Describe the network a worker builds.

    Args:
        choice: the training choice.
        weights: the cached pretrained weights.

    Returns:
        ``{id, variant, model, size, mean, std, interpolation, weights}``.
    """
    preprocessing = choice.component.preprocessing
    return {
        "id": choice.component.id,
        "variant": choice.component_variant.id,
        "model": choice.component_variant.model,
        "size": int(choice.params.get("image_size", preprocessing["size"])),
        "mean": preprocessing["mean"],
        "std": preprocessing["std"],
        "interpolation": preprocessing["interpolation"],
        "weights": None if weights is None else str(weights),
    }


def worker_spec(
    job_id: str,
    family: Family,
    variant: str,
    device: str,
    op: str,
    params: dict[str, Any],
    component: JsonObject,
    inputs: JsonObject,
) -> JsonObject:
    """Write the spec of a fine-tuning operation.

    Args:
        job_id: the job.
        family: the family.
        variant: the variant id.
        device: the device id.
        op: ``fit``, ``predict`` or ``export``.
        params: the resolved parameters.
        component: the network (``component_spec``).
        inputs: the inputs of the operation.

    Returns:
        The spec.
    """
    return {
        "protocol": PROTOCOL_VERSION,
        "job": job_id,
        "op": op,
        "family": family.id,
        "family_version": family.version,
        "worker": str(family.worker),
        "variant": variant,
        "device": device,
        "threads": (os.cpu_count() or 1) if device == CPU else 0,
        "seed": int(params.get("seed", 0)),
        "params": params,
        "component": component,
        "inputs": inputs,
        "out_dir": "out",
    }


def read_scores(folder: Path, name: str, classes: int) -> tuple[list[str], np.ndarray]:
    """Read the scores a worker wrote.

    Args:
        folder: the output folder.
        name: the file stem (``scores`` or ``validation``).
        classes: the number of classes.

    Returns:
        The image ids and float64 scores ``(n, classes)``; empty when the files are missing.

    Raises:
        DamagedFile: if the two files disagree.
    """
    ids_path, scores_path = folder / f"{name}.ids.json", folder / f"{name}.npy"
    if not ids_path.is_file() or not scores_path.is_file():
        return [], np.zeros((0, classes))
    ids = [str(item) for item in json.loads(ids_path.read_text(encoding="utf-8"))]
    scores = np.load(scores_path).astype(np.float64)
    if scores.shape != (len(ids), classes):
        raise DamagedFile(scores_path)
    return ids, scores


def guesses_from(
    ids: list[str], scores: np.ndarray, classes: list[str], threshold: float, number: int, run: str
) -> dict[str, JsonObject]:
    """Turn softmax scores into answers in the shape of a suggestion.

    Args:
        ids: the image of each row.
        scores: ``(n, classes)``.
        classes: the class ids of the columns.
        threshold: the margin from which an answer is Likely.
        number: the model number.
        run: the job that computed the scores.

    Returns:
        Image id to ``{class, score, level, margin, top, near, model, run}`` (``near`` is empty: a
        fine-tuned network has no examples to show).
    """
    answers: dict[str, JsonObject] = {}
    for row, image_id in enumerate(ids):
        order = np.argsort(-scores[row], kind="stable")
        best = float(scores[row, order[0]])
        margin = best - float(scores[row, order[1]]) if len(order) > 1 else best
        answers[image_id] = {
            "class": classes[int(order[0])],
            "score": round(best, 4),
            "level": LIKELY if margin >= threshold else UNCERTAIN,
            "margin": round(margin, 4),
            "top": [
                {"class": classes[int(i)], "score": round(float(scores[row, i]), 4)} for i in order[:TOP_KEPT]
            ],
            "near": [],
            "model": number,
            "run": run,
        }
    return answers


def rejected_by_image(entries: dict[str, LabelEntry | None]) -> dict[str, tuple[str, ...]]:
    """Give the classes a person rejected on each image, to count the levels as Label shows them.

    Args:
        entries: image id to label index entry.

    Returns:
        Image id to its rejected classes (images without any are left out).
    """
    return {
        image_id: entry.rejected
        for image_id, entry in entries.items()
        if entry is not None and entry.rejected
    }


def measure_answers(
    answers: dict[str, JsonObject], entries: dict[str, LabelEntry | None], groups: dict[str, str]
) -> JsonObject:
    """Measure answers on the reference images (the ones that are in the evaluation).

    Args:
        answers: image id to answer.
        entries: image id to label index entry.
        groups: image id to near-duplicate group.

    Returns:
        The measure of ``ml/measure/measure.py`` with ``without_answer``: reference images that got no answer.
    """
    truth, answered, levels, group_ids = [], [], [], []
    reference_total = 0
    for image_id, entry in entries.items():
        if entry is None or not entry.in_evaluation or entry.reference is None:
            continue
        reference_total += 1
        answer = answers.get(image_id)
        if answer is None:
            continue
        truth.append(entry.reference)
        answered.append(str(answer["class"]))
        levels.append(str(answer["level"]))
        group_ids.append(groups.get(image_id, image_id))
    result = measure(truth, answered, levels, group_ids)
    result["without_answer"] = reference_total - len(truth)
    return result


class EpochLog(RunLog):
    """Keeps the history of a training and rewrites its run log at each ``epoch`` line.

    Args:
        project_dir: the project folder.
        job_id: the job.
        run: the run log so far.
    """

    def __call__(self, message: Message) -> None:
        """Record an ``epoch`` line; other lines are ignored.

        Args:
            message: a protocol line.
        """
        if message.type != EPOCH:
            return
        self.history.append({"epoch": message.fields["epoch"], **message.fields["metrics"]})
        self.write(epochs=message.fields["epochs"])


def run_train(
    images: Images,
    labels: Labels,
    python: Path,
    project_id: str,
    annotation_type: str,
    choice: Choice,
    consent: bool,
    limits: Limits | None,
    context: JobContext,
) -> JsonObject:
    """Run a training (the function the scheduler calls).

    Args:
        images: the image store.
        labels: the label store.
        python: the ML Python.
        project_id: the project.
        annotation_type: the annotation type.
        choice: the family, variant, device and parameters.
        consent: whether the person agreed to download the weights.
        limits: the watchdog times; None uses the defaults.
        context: the job context.

    Returns:
        ``{cancelled, model, type, family, variant, epochs_run, best_epoch, validation, measure, levels,
        seconds}``; only ``cancelled`` and ``history`` after a cancel.

    Raises:
        NotEnoughExamples: if fewer than two classes have enough examples when the job starts.
    """
    started = time.monotonic()
    root = images.projects.workspace.root
    project_dir = images.projects.path_of(project_id)
    family = choice.family
    minimum = int(family.needs.get("min_per_class", 1))
    support, left_out = trainable_support(
        labels.support(project_id, annotation_type=annotation_type), minimum
    )
    classes = sorted(set(support.values()))
    if len(classes) < MIN_CLASSES:
        raise NotEnoughExamples(len(classes), MIN_CLASSES, minimum)
    groups_found = load_groups(project_dir)
    groups = {} if groups_found is None else groups_found.by_image
    split = split_support(
        support, groups, float(choice.params["validation_share"]), int(choice.params["seed"])
    )
    log = EpochLog(
        project_dir,
        context.job_id,
        {
            "type": annotation_type,
            "kind": FINETUNE_RUN,
            "family": family.id,
            "variant": choice.variant["id"],
            "device": choice.device,
            "params": choice.params,
            "state": "running",
            "started": now_iso(),
            "split": split.describe(support, groups),
            "support": {"images": len(support)},
            "model": None,
        },
    )
    log.write()
    try:
        weights = ensure_weights(
            root, choice.component, choice.component_variant, consent, context.progress, context.cancelled
        )
    except DownloadCancelled:
        log.write(state="cancelled", finished=now_iso())
        return {"cancelled": True, "history": []}
    entries = open_entries(labels, project_id, annotation_type)
    inputs: JsonObject = {
        "classes": classes,
        "train": items_of(images, project_id, split.train, support),
        "validation": items_of(images, project_id, split.validation, support),
        "predict": items_of(images, project_id, unlabelled(entries)),
    }
    spec = worker_spec(
        context.job_id,
        family,
        str(choice.variant["id"]),
        choice.device,
        "fit",
        choice.params,
        component_spec(choice, weights),
        inputs,
    )
    folder = run_dir(root, context.job_id)
    try:
        outcome = run_worker(python, spec, folder, context, limits, log)
    except AppError as error:
        log.write(state="failed", finished=now_iso(), error=error.code)
        raise
    result = outcome.result
    if outcome.cancelled or not result.get("trained"):
        shutil.rmtree(folder, ignore_errors=True)
        log.write(state="cancelled", finished=now_iso())
        return {"cancelled": True, "history": log.history}
    out = folder / "out"
    valid_ids, valid_scores = read_scores(out, "validation", len(classes))
    position = {name: index for index, name in enumerate(classes)}
    valid_y = np.array([position[support[image_id]] for image_id in valid_ids], dtype=np.int64)
    threshold, calibration = margin_calibration(valid_scores, valid_y)
    ids, scores = read_scores(out, "scores", len(classes))
    number = reserve_number(project_dir)
    answers = guesses_from(ids, scores, classes, threshold, number, context.job_id)
    measured = measure_answers(answers, entries, groups)
    target = version_dir(project_dir, number) / WEIGHTS_FILE
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(out / WEIGHTS_FILE), str(target))
    write_answers(project_dir, number, answers)
    levels = shown_level_counts(answers, rejected_by_image(entries))
    weights_info = choice.component_variant.weights
    card: JsonObject = {
        "type": annotation_type,
        "family": family.id,
        "family_version": family.version,
        "approach": FINETUNE,
        "created": now_iso(),
        "job": context.job_id,
        "variant": choice.variant["id"],
        "component": {
            "id": choice.component.id,
            "variant": choice.component_variant.id,
            "model": choice.component_variant.model,
            "weights": None
            if weights_info is None
            else {
                "repo": weights_info.repo,
                "revision": weights_info.revision,
                "sha256": weights_info.sha256,
                "licence": weights_info.licence,
            },
            "licence_verified": bool(choice.component.licence.get("verified")),
        },
        "params": choice.params,
        "classes": classes,
        "support": {
            "n": len(support),
            "per_class": dict(sorted(Counter(support.values()).items())),
            "left_out": left_out,
            "fingerprint": data_fingerprint(family.id, str(choice.variant["id"]), support),
        },
        "split": split.describe(support, groups),
        "history": result.get("history", []),
        "epochs_run": result.get("epochs_run"),
        "best_epoch": result.get("best_epoch"),
        "validation": result.get("validation"),
        "head": {"margin_threshold": finite_or_none(threshold), "likely": calibration, "rule": LEVEL_RULE},
        "suggested": {"n": len(answers), **{level: levels.get(level, 0) for level in (LIKELY, UNCERTAIN)}},
        "measure": measured,
        "artefact": {"kind": "weights", "file": WEIGHTS_FILE, "bytes": target.stat().st_size},
        "env": {
            "device": choice.device,
            "python": outcome.hello.get("python"),
            "torch": result.get("torch"),
            "timm": result.get("timm"),
        },
        "timing": {
            "train_seconds": result.get("train_seconds"),
            "predict_seconds": result.get("predict_seconds"),
            "seconds": round(time.monotonic() - started, 2),
        },
    }
    write_card(project_dir, number, card, list(support))
    shutil.rmtree(folder, ignore_errors=True)
    log.write(state="done", finished=now_iso(), model=number)
    return {
        "cancelled": False,
        "model": number,
        "type": annotation_type,
        "family": family.id,
        "variant": choice.variant["id"],
        "epochs_run": result.get("epochs_run"),
        "best_epoch": result.get("best_epoch"),
        "validation": result.get("validation"),
        "measure": measured,
        "levels": {level: levels.get(level, 0) for level in (LIKELY, UNCERTAIN)},
        "seconds": card["timing"]["seconds"],
    }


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

    Returns:
        The queued ``ml_train`` job.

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
        run_train, images, labels, devices.python, project_id, annotation_type, choice, consent, limits
    )
    job_params = {
        "type": annotation_type,
        "family": choice.family.id,
        "variant": choice.variant["id"],
        "device": choice.device,
        "epochs": int(choice.params.get("epochs", 0)),
    }
    return scheduler.submit(TRAIN, run, project_id, job_params, lane=choice.device)


def version_card(project_dir: Path, annotation_type: str, number: int) -> JsonObject:
    """Read the card of a version of an annotation type.

    Args:
        project_dir: the project folder.
        annotation_type: the annotation type.
        number: the version.

    Returns:
        The card.

    Raises:
        ModelNotFound: if the type has no such version (or its card is damaged).
    """
    try:
        card = read_card(project_dir, number)
    except DamagedFile as error:
        raise ModelNotFound(number) from error
    if card.get("type") != annotation_type:
        raise ModelNotFound(number)
    return card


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
    folder = run_dir(images.projects.workspace.root, context.job_id)
    outcome = run_worker(python, spec, folder, context, limits)
    if outcome.cancelled:
        shutil.rmtree(folder, ignore_errors=True)
        return {"cancelled": True, "model": number}
    ids, scores = read_scores(folder / "out", "scores", len(classes))
    shutil.rmtree(folder, ignore_errors=True)
    threshold = card.get("head", {}).get("margin_threshold")
    answers = guesses_from(
        ids, scores, classes, float("inf") if threshold is None else float(threshold), number, context.job_id
    )
    current = writes_suggestions(project_dir, annotation_type, number)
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

    Returns:
        The queued ``ml_predict`` job.

    Raises:
        ProjectNotFound: if the project does not exist.
        TypeNotFound: if the project does not have the annotation type.
        ModelNotCurrent: if no version is current or another one is.
        ModelNotFound: if the version does not exist.
        ModelNotPredictable: if the version is of the memory family.
        FamilyNotFound: if its family is no longer in the catalogue.
    """
    require_type(images.projects.get(project_id), annotation_type)
    project_dir = images.projects.path_of(project_id)
    current = read_current(project_dir, annotation_type)
    number = current if model is None else model
    if number is None or number != current:
        raise ModelNotCurrent(0 if number is None else number, current)
    card = version_card(project_dir, annotation_type, number)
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
    return scheduler.submit(PREDICT, run, project_id, params, lane=resolved)
