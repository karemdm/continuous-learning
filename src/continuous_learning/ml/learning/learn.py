"""The ``learn_and_suggest`` job: learn from the examples of a project type and suggest for the rest.

It is the ``memory`` classification families end to end (``cls-memory-dinov2``, ``cls-memory-siglip2``,
``cls-memory-timm``): the
same loop whatever the backbone, which is the first component of the family. It serves the annotation types
whose label is the class of the whole image. The job runs on the **light lane** (NumPy only: the head is
fitted in the server) and does:

1. **Embeddings.** ``submit_learn`` first looks for images without an embedding. If there are some, it queues
   the ``ml_embed`` job (which asks for the consent to download the weights the first time) and that job
   queues this one when it finishes; otherwise this job is queued at once.
2. **Support.** The examples are the labels a person made, corrected or confirmed (``Labels.support``): never
   a reference label, never a guess of a model.
3. **Head.** ``heads.fit`` picks prototype, ridge or k-NN by leave-one-out and calibrates the levels.
4. **Measure.** The answers for the reference images (the ones no person has labelled) are compared with the
   reference classes: accuracy, macro-F1 and recall per class with a seeded group-bootstrap interval, or
   "not enough data" below the floor (``ml/measure/measure.py``).
5. **Card.** ``models/m<N>/card.json`` (``ml/versions/models.py``), written once, with the head next to it
   (``head.npz``: what the ONNX export of the version fuses with the backbone).
6. **Suggestions.** Every image nobody labelled gets a guess: the top class, the level, the three best classes
   and the three nearest examples; a class a person rejected on an image is skipped there (the next one is
   offered, at most Uncertain; the card counts those images in ``rejections``). Rejections never enter the
   support, a head or the measure. The guesses are kept with the card (``ml/versions/versions.py``) and
   written in the ``suggestions`` of the label files while no version was made current, or when this one is;
   labels, provenance and ``rev`` are never touched.
7. **Order.** The images it answered for, but the ones kept to measure, are put in the most useful order
   (``ml/embeddings/ranking.py``) and kept as ``models/m<N>/order.json`` for "Most useful first" in the Label
   screen.

A new learning (after new labels) is a new job and a new card; the suggestions of the last one replace the
previous ones.
"""

import hashlib
import json
import time
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from functools import partial
from typing import Any

import numpy as np

from continuous_learning.core.errors import AppError
from continuous_learning.core.errors_ml import FamilyNotMemory, NotEnoughExamples
from continuous_learning.core.scheduler import LIGHT, Job, JobContext, Run, Scheduler
from continuous_learning.core.storage import JsonObject
from continuous_learning.core.workspace import now_iso
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.classes.filters import ensure_classifier_type
from continuous_learning.labeling.classes.label_index import LabelEntry
from continuous_learning.labeling.classes.review import TOP_KEPT, shown_level_counts
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.catalog.components import Components
from continuous_learning.ml.catalog.families import Families, Family
from continuous_learning.ml.core.groups import load_groups
from continuous_learning.ml.core.runner import Limits
from continuous_learning.ml.embeddings.embed import (
    DEFAULT_COMPONENT,
    EMBED,
    Extractor,
    choose_extractor,
    submit_embed,
)
from continuous_learning.ml.embeddings.embeddings import EmbeddingStore
from continuous_learning.ml.embeddings.heads import (
    DONT_KNOW,
    HEAD_AUTO,
    LEVELS,
    MIN_CLASSES,
    MIN_PER_CLASS,
    Model,
    Predictions,
    fit,
    head_arrays,
)
from continuous_learning.ml.embeddings.ranking import most_useful_order, pool_of
from continuous_learning.ml.envs.devices import AUTO, CPU, DeviceProbe, resolve_device
from continuous_learning.ml.measure.measure import measure
from continuous_learning.ml.versions.models import (
    HEAD_FILE,
    list_cards,
    reserve_number,
    write_card,
    write_head,
)
from continuous_learning.ml.versions.versions import (
    CANCELLED,
    DONE,
    FAILED,
    MEMORY_RUN,
    RUNNING,
    TRAIN_ORIGIN,
    RunLog,
    write_answers,
    write_order,
    writes_suggestions,
)
from continuous_learning.projects.project_models import CLASSIFICATION, require_type

LEARN = "learn_and_suggest"
FAMILY_ID = "cls-memory-dinov2"  # the family of a learning that names none (Label, Data and older clients)
FAMILY_VERSION = 1
MEMORY = "memory"
CLASSIFICATION_FUNCTIONALITY = "classification"
NEW_LABELS_HINT = 5  # new examples since the last model from which the screens offer to learn again
EVERYTHING = 10**9
READING = "reading"  # the steps of a learning from examples, written in its run log as ``step``
LEARNING = "learning"
MEASURING = "measuring"
WRITING = "writing"
IMAGES_UNIT = "images"  # an example of classification is an image
BOXES_UNIT = "boxes"  # an example of detection is a box
OBJECTS_UNIT = "objects"  # an example of segmentation is a polygon or a mask


@dataclass(frozen=True)
class LearnState:
    """What a project type can do now: whether it can learn and how far it is from its last model.

    Attributes:
        support: examples (labels a person made, corrected or confirmed).
        per_class: examples per class (every class of the type is listed).
        classes_ready: classes with at least ``MIN_PER_CLASS`` examples.
        can_learn: True when at least ``MIN_CLASSES`` classes are ready.
        latest: the number of the newest model, or None.
        new_since_last: examples more than the newest model learned from (0 without a model).
        unit: what one example of ``per_class`` is: ``images`` (classification), ``boxes`` (detection) or
            ``objects`` (segmentation).
        min_classes: the least classes that must be ready to learn.
        reason: what is missing, as a code the screens put in words (the anomaly type: ``need_normal``
            before it can learn, ``need_normal_for_suggestions`` before it can suggest), or None.
        needed: how many more images ``reason`` asks for (None without a reason).
        detection_ready: True when the project has a current detection version (a segmentation family that
            derives its masks from the boxes needs one).
    """

    support: int
    per_class: dict[str, int]
    classes_ready: int
    can_learn: bool
    latest: int | None
    new_since_last: int
    unit: str = IMAGES_UNIT
    min_classes: int = MIN_CLASSES
    reason: str | None = None
    needed: int | None = None
    detection_ready: bool = False


def learn_state(images: Images, labels: Labels, project_id: str, annotation_type: str) -> LearnState:
    """Say whether a project type can learn and how many examples came after its last model.

    Args:
        images: the image store (it knows the project folder).
        labels: the label store.
        project_id: the project.
        annotation_type: the annotation type.

    Returns:
        The state.

    Raises:
        ProjectNotFound: if the project does not exist.
        TypeNotFound: if the project does not have the annotation type.
        TypeNotAvailable: if the label of the annotation type is not the class of the whole image.
    """
    project = images.projects.get(project_id)
    require_type(project, annotation_type)
    ensure_classifier_type(annotation_type)
    support = labels.support(project_id, annotation_type=annotation_type)
    counts = Counter(support.values())
    per_class = {item.id: counts.get(item.id, 0) for item in project.classes_of(annotation_type)}
    ready = sum(1 for count in per_class.values() if count >= MIN_PER_CLASS)
    cards = list_cards(images.projects.path_of(project_id), annotation_type)
    last = cards[-1] if cards else None
    learned = 0 if last is None else int(last["support"]["n"])
    return LearnState(
        support=len(support),
        per_class=per_class,
        classes_ready=ready,
        can_learn=ready >= MIN_CLASSES,
        latest=None if last is None else int(last["number"]),
        new_since_last=0 if last is None else max(0, len(support) - learned),
    )


def support_fingerprint(extractor_fp: str, support: dict[str, str]) -> str:
    """Fingerprint a support: the same examples, classes and extractor always give the same text.

    Args:
        extractor_fp: the extractor fingerprint.
        support: image id to class id.

    Returns:
        The first 16 hex digits of a SHA-256.
    """
    text = json.dumps([extractor_fp, sorted(support.items())], separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def guess_of(
    row: int,
    predictions: Predictions,
    support_ids: list[str],
    support_classes: list[str],
    number: int,
    run: str,
) -> JsonObject:
    """Write the suggestion of one image.

    Args:
        row: the row of the image in the predictions.
        predictions: the answers.
        support_ids: the image id of each support row.
        support_classes: the class id of each support row.
        number: the model number.
        run: the id of the job.

    Returns:
        ``class``, ``score`` (0 to 1, never shown as a percentage), ``level``, ``margin``, ``top`` (the best
        classes with their scores), ``near`` (the nearest examples: ``image``, ``class``, ``similarity``),
        ``model`` and ``run``.
    """
    ranked = predictions.ranked(row, TOP_KEPT)
    return {
        "class": predictions.classes[int(predictions.top[row])],
        "score": round(min(max(ranked[0][1], 0.0), 1.0), 4),
        "level": predictions.level[row],
        "margin": round(float(predictions.margin[row]), 4),
        "top": [{"class": name, "score": round(score, 4)} for name, score in ranked],
        "near": [
            {
                "image": support_ids[int(index)],
                "class": support_classes[int(index)],
                "similarity": round(float(similarity), 4),
            }
            for index, similarity in zip(predictions.near[row], predictions.near_sim[row], strict=True)
        ],
        "model": number,
        "run": run,
    }


def reference_rows(ids: list[str], entries: dict[str, LabelEntry | None]) -> tuple[list[int], list[str]]:
    """Find the images that measure: they have a reference nobody has seen.

    Args:
        ids: the images with an embedding, in the order of the predictions.
        entries: the label index entry of every image.

    Returns:
        Their rows in ``ids`` and their reference classes.
    """
    rows: list[int] = []
    truth: list[str] = []
    for row, image_id in enumerate(ids):
        entry = entries.get(image_id)
        if entry is not None and entry.in_evaluation and entry.reference is not None:
            rows.append(row)
            truth.append(entry.reference)
    return rows, truth


def measure_model(
    model: Model,
    predictions: Predictions,
    ids: list[str],
    entries: dict[str, LabelEntry | None],
    groups: dict[str, str],
    reference_total: int,
) -> JsonObject:
    """Measure a model on the reference images.

    Args:
        model: the model.
        predictions: its answers for ``ids``.
        ids: the images with an embedding that nobody labelled.
        entries: the label index entry of every image.
        groups: the near-duplicate group of each image (an image without one is its own group).
        reference_total: how many images are in the reference (some may have no embedding).

    Returns:
        The measure (see ``ml/measure/measure.py``) with ``without_embedding``, the reference images that
        could not be measured for lack of an embedding.
    """
    rows, truth = reference_rows(ids, entries)
    answered = [model.classes[int(predictions.top[row])] for row in rows]
    levels = [predictions.level[row] for row in rows]
    group_ids = [groups.get(ids[row], ids[row]) for row in rows]
    result = measure(truth, answered, levels, group_ids)
    result["without_embedding"] = reference_total - len(rows)
    return result


def useful_order(
    ids: list[str],
    targets: np.ndarray,
    support: np.ndarray,
    predictions: Predictions,
    entries: dict[str, LabelEntry | None],
    groups: dict[str, str],
    round_number: int = 1,
) -> list[tuple[str, str | None]]:
    """Order the images a version answered for, most useful first (``ml/embeddings/ranking.py``).

    The images kept to measure are left out before ranking, not after: they are neither candidates nor
    examples, so the order of every other image does not depend on them (the blind rule).

    Args:
        ids: the images with an embedding that nobody labelled, in the order of the predictions.
        targets: their embeddings.
        support: the embeddings of the examples.
        predictions: the answers of the version for ``ids``.
        entries: the label index entry of every image.
        groups: the near-duplicate group of each image (an image without one is its own group).
        round_number: the round of the learning (its version number): the order explores in the first rounds
            and refines from the third (``ml/embeddings/ranking.py``).

    Returns:
        ``(image id, reason)``, most useful first.
    """
    rows = [
        row
        for row, image_id in enumerate(ids)
        if not ((entry := entries.get(image_id)) and entry.in_evaluation)
    ]
    order = most_useful_order(
        targets[rows],
        support,
        predictions.margin[rows],
        [predictions.level[row] for row in rows],
        [groups.get(ids[row], ids[row]) for row in rows],
        pool=pool_of(round_number),
    )
    return [(ids[rows[int(index)]], reason) for index, reason in zip(order.rows, order.reasons, strict=True)]


def suggestions_of(
    guesses: list[tuple[str, JsonObject]], context: JobContext
) -> Iterator[tuple[str, JsonObject]]:
    """Hand the guesses to the label store one by one, reporting the progress.

    Args:
        guesses: ``(image id, guess)``.
        context: the job context.

    Yields:
        The same pairs.
    """
    for done, pair in enumerate(guesses):
        context.progress(done, len(guesses))
        yield pair
    context.progress(len(guesses), len(guesses))


@dataclass(frozen=True)
class MemoryFamily:
    """The family a learning runs for and the backbone component it embeds with.

    Attributes:
        id: the family id (``cls-memory-siglip2``).
        version: its ``family_version``.
        component: the component id of its backbone.
        variant: the variant of that component a variant of the family names (``convnext-t`` of
            ``cls-memory-timm`` is ``tiny`` of ``convnext``), the variant asked for when the family names
            none, or None for the default of the device.
    """

    id: str
    version: int
    component: str
    variant: str | None = None


def memory_family(
    families: Families, family_id: str, component_id: str | None = None, variant_id: str | None = None
) -> MemoryFamily:
    """Resolve the family of a learning, its backbone and the variant of the backbone.

    A family with several backbones (``cls-memory-timm``: ConvNeXt or EfficientNet) names the component of
    each of its variants (``component_variant``); a variant of the family then chooses the backbone.

    Args:
        families: the family catalogue.
        family_id: the family asked for.
        component_id: a component that replaces the backbone of the family (tests and advanced use), or None
            for the backbone of the variant, else the first component of the family.
        variant_id: a variant of the family or of its component, or None for the default of the device.

    Returns:
        The family id, its version, the component to embed with and its variant.

    Raises:
        FamilyNotFound: if the family does not exist.
        FamilyNotMemory: if it is not a ``memory`` classification family with a backbone.
    """
    family: Family = families.get(family_id)
    if (
        family.approach != MEMORY
        or family.functionality != CLASSIFICATION_FUNCTIONALITY
        or not family.components
    ):
        raise FamilyNotMemory(family.id)
    if component_id is None:
        named = next((item for item in family.variants if item["id"] == variant_id), {})
        component, _, variant = str(named.get("component_variant", "")).partition(":")
        if component and variant:
            return MemoryFamily(family.id, family.version, component, variant)
    return MemoryFamily(family.id, family.version, component_id or family.components[0], variant_id)


def memory_run(
    annotation_type: str,
    extractor: Extractor,
    head: str,
    family: MemoryFamily,
    support: int,
    origin: str = TRAIN_ORIGIN,
) -> JsonObject:
    """Give the first run log of a learning from examples.

    Args:
        annotation_type: the annotation type.
        extractor: the extractor whose embeddings are used.
        head: the head asked for.
        family: the family.
        support: the examples it starts from.
        origin: where it came from: ``train`` (a person asked) or ``auto`` (it learned again on its own).

    Returns:
        The log, ``running`` at its first step.
    """
    return {
        "type": annotation_type,
        "kind": MEMORY_RUN,
        "origin": origin,
        "family": family.id,
        "variant": extractor.variant.id,
        "device": CPU,  # the head is fitted by the light lane, on the CPU of the server
        "params": {"head": head, "views": extractor.views},
        "state": RUNNING,
        "step": READING,
        "started": now_iso(),
        "support": {"images": support},
        "model": None,
    }


def run_learn(
    images: Images,
    labels: Labels,
    project_id: str,
    annotation_type: str,
    extractor: Extractor,
    head: str,
    family: MemoryFamily,
    context: JobContext,
    origin: str = TRAIN_ORIGIN,
) -> JsonObject:
    """Run the job (the function the scheduler calls).

    Args:
        images: the image store.
        labels: the label store.
        project_id: the project.
        annotation_type: the annotation type.
        extractor: the extractor whose embeddings are used.
        head: ``auto``, ``prototype``, ``ridge`` or ``knn``.
        family: the family the card names.
        context: the job context.
        origin: ``train`` (a person asked) or ``auto``; it goes in the run log.

    Returns:
        ``{model, type, family, head, support, per_class, suggested, levels, measure, extractor_fp, seconds,
        cancelled}``; a cancel before the card was written gives only ``cancelled`` true. The run log of the
        learning (``models/runs/<job>.json``, kind ``memory``) is written at the start, at each step and at
        the end, ``failed`` with the code of the error.

    Raises:
        NotEnoughExamples: if fewer than two classes have two examples that are embedded.
    """
    project_dir = images.projects.path_of(project_id)
    support = labels.support(project_id, annotation_type=annotation_type)
    log = RunLog(
        project_dir,
        context.job_id,
        memory_run(annotation_type, extractor, head, family, len(support), origin),
    )
    log.write()
    try:
        result = learn_steps(
            images, labels, project_id, annotation_type, extractor, head, family, context, log
        )
    except AppError as error:
        log.write(state=FAILED, finished=now_iso(), error=error.code)
        raise
    if result["cancelled"]:
        log.write(state=CANCELLED, finished=now_iso())
    else:
        log.write(state=DONE, finished=now_iso(), model=result["model"])
    return result


def learn_steps(
    images: Images,
    labels: Labels,
    project_id: str,
    annotation_type: str,
    extractor: Extractor,
    head: str,
    family: MemoryFamily,
    context: JobContext,
    log: RunLog,
) -> JsonObject:
    """Learn from the examples, measure, write the version and its suggestions, naming each step in the log.

    Args:
        images: the image store.
        labels: the label store.
        project_id: the project.
        annotation_type: the annotation type.
        extractor: the extractor whose embeddings are used.
        head: ``auto``, ``prototype``, ``ridge`` or ``knn``.
        family: the family the card names.
        context: the job context.
        log: the run log of the learning.

    Returns:
        What ``run_learn`` returns.

    Raises:
        NotEnoughExamples: if fewer than two classes have two examples that are embedded.
    """
    started = time.monotonic()
    project_dir = images.projects.path_of(project_id)
    store = EmbeddingStore(images.projects.workspace.root, extractor.fingerprint)
    support = labels.support(project_id, annotation_type=annotation_type)
    support_ids, vectors = store.load(list(support))
    support_classes = [support[image_id] for image_id in support_ids]
    counts = Counter(support_classes)
    ready = sum(1 for count in counts.values() if count >= MIN_PER_CLASS)
    if ready < MIN_CLASSES:
        raise NotEnoughExamples(ready, MIN_CLASSES, MIN_PER_CLASS)
    log.write(step=LEARNING, support={"images": len(support_ids)})
    model = fit(vectors, support_classes, head)
    _, page = labels.list_images(project_id, "all", 0, EVERYTHING, annotation_type=annotation_type)
    entries = {record.id: entry for record, entry in page}
    todo = [image_id for image_id, entry in entries.items() if entry is None or entry.class_id is None]
    ids, targets = store.load(todo)
    predictions = (
        model.predict(targets) if ids else model.predict(np.zeros((0, vectors.shape[1]), np.float32))
    )
    log.write(step=MEASURING)
    stored = load_groups(project_dir)
    by_image = {} if stored is None else stored.by_image
    reference_total = sum(1 for entry in entries.values() if entry is not None and entry.in_evaluation)
    measured = measure_model(model, predictions, ids, entries, by_image, reference_total)
    if context.cancelled():
        return {"cancelled": True}
    # images whose suggestion skips a class a person rejected (never one kept to measure: a count of those
    # would tell which images are in the reference)
    rejections = sum(
        1
        for image_id in ids
        if (entry := entries.get(image_id)) is not None and entry.rejected and not entry.in_evaluation
    )
    log.write(step=WRITING)
    number = reserve_number(project_dir)
    guesses = [
        (image_id, guess_of(row, predictions, support_ids, support_classes, number, context.job_id))
        for row, image_id in enumerate(ids)
    ]
    # the levels a person will see: after the rejections and their cap (the same count as the Label list)
    levels = shown_level_counts(
        dict(guesses), {image_id: entry.rejected for image_id, entry in entries.items() if entry is not None}
    )
    head_file = write_head(project_dir, number, head_arrays(model))
    per_class = {name: int(counts.get(name, 0)) for name in sorted(counts)}
    card: JsonObject = {
        "type": annotation_type,
        "family": family.id,
        "family_version": family.version,
        "approach": MEMORY,
        "artefact": {"kind": "head", "files": [HEAD_FILE], "bytes": head_file.stat().st_size},
        "created": now_iso(),
        "job": context.job_id,
        "extractor": {
            "fingerprint": extractor.fingerprint,
            "component": extractor.component.id,
            "variant": extractor.variant.id,
            "size": extractor.size,
            "views": extractor.views,
        },
        "head": model.describe(),
        "support": {
            "n": len(support_ids),
            "per_class": per_class,
            "fingerprint": support_fingerprint(
                extractor.fingerprint, dict(zip(support_ids, support_classes, strict=True))
            ),
        },
        "suggested": {"n": len(ids), **{level: levels.get(level, 0) for level in LEVELS}},
        "rejections": rejections,
        "measure": measured,
        "seconds": round(time.monotonic() - started, 2),
    }
    write_card(project_dir, number, card, support_ids)
    write_answers(project_dir, number, dict(guesses))
    ordered = useful_order(ids, targets, vectors, predictions, entries, by_image, number)
    write_order(project_dir, number, ordered)
    written = 0
    if writes_suggestions(project_dir, annotation_type, number):
        written = labels.suggest_many(
            project_id, suggestions_of(guesses, context), annotation_type=annotation_type
        )
    return {
        "cancelled": False,
        "model": number,
        "type": annotation_type,
        "family": family.id,
        "head": model.head,
        "support": len(support_ids),
        "per_class": per_class,
        "suggested": written,
        "levels": {level: levels.get(level, 0) for level in LEVELS},
        "dont_know": levels.get(DONT_KNOW, 0),
        "measure": measured,
        "extractor_fp": extractor.fingerprint,
        "seconds": round(time.monotonic() - started, 2),
    }


def chain_learn(
    scheduler: Scheduler, project_id: str, params: dict[str, Any], run: Run, embedded: JsonObject
) -> str:
    """Queue the learning when the embedding that came first has finished.

    Args:
        scheduler: the job queue.
        project_id: the project.
        params: what the interface shows about the job.
        run: the function of the learning job (the context goes last).
        embedded: the result of the embed job (unused: the learning reads the cache).

    Returns:
        The id of the queued job.
    """
    del embedded
    return scheduler.submit(LEARN, run, project_id, params, lane=LIGHT).id


def submit_learn(
    scheduler: Scheduler,
    images: Images,
    labels: Labels,
    components: Components,
    devices: DeviceProbe,
    project_id: str,
    annotation_type: str = CLASSIFICATION,
    component_id: str = DEFAULT_COMPONENT,
    variant_id: str | None = None,
    device: str = AUTO,
    consent: bool = False,
    size: int | None = None,
    head: str = HEAD_AUTO,
    limits: Limits | None = None,
    views: int = 1,
    family: MemoryFamily | None = None,
    origin: str = TRAIN_ORIGIN,
) -> Job:
    """Queue the learning of a project type; first the embedding when some images have none.

    Args:
        scheduler: the job queue.
        images: the image store.
        labels: the label store.
        components: the component catalogue.
        devices: the device probe of the ML Python.
        project_id: the project.
        annotation_type: the annotation type (its label must be the class of the whole image).
        component_id: the backbone component.
        variant_id: the variant, or None for the default of the device.
        device: ``auto`` or a device id (it only matters when images must be embedded).
        consent: whether the person agreed to download the weights.
        size: the input size, or None for the default.
        head: ``auto``, ``prototype``, ``ridge`` or ``knn``.
        limits: the watchdog times of the embed job; None uses the defaults.
        views: 1 for images with an orientation; 4 (the four rotations) or 8 (the eight symmetries) for
            images without one: the embeddings of the support and of the queries are averaged over them.
        family: the family the card names (``memory_family``), or None for ``cls-memory-dinov2``.
        origin: ``train`` (a person asked, the default) or ``auto`` (``ml/learning/auto_learn.py``): the job
        is shown
            as started from there and its run log says so.

    Returns:
        The queued job: ``ml_embed`` (its result has ``next_job``, the learning, when it finishes) or, when
        every image is embedded, ``learn_and_suggest``. When the same learning (the same type, family,
        component, variant, head and views) is already waiting or running, that job is returned and nothing is
        queued, so a second click or a reloaded page follows the job that exists.

    Raises:
        ProjectNotFound: if the project does not exist.
        TypeNotFound: if the project does not have the annotation type.
        TypeNotAvailable: if the label of the annotation type is not the class of the whole image.
        NotEnoughExamples: if fewer than two classes have two examples.
        ComponentNotFound: if the component or the variant does not exist.
        DeviceUnavailable: if the device was not detected.
        MlPythonUnavailable: if the ML Python does not answer.
        ComponentNotInstalled: if the ML Python lacks a module of the component.
        WeightsConsentRequired: if the weights must be downloaded and ``consent`` is false.
        ValueError: if the size or the views are not allowed.
    """
    state = learn_state(images, labels, project_id, annotation_type)
    if not state.can_learn:
        raise NotEnoughExamples(state.classes_ready, MIN_CLASSES, MIN_PER_CLASS)
    component = components.get(component_id)
    extractor = choose_extractor(component, variant_id, resolve_device(device, devices.get()), size, views)
    store = EmbeddingStore(scheduler.workspace.root, extractor.fingerprint)
    chosen = family or MemoryFamily(FAMILY_ID, FAMILY_VERSION, component.id)
    run = partial(
        run_learn, images, labels, project_id, annotation_type, extractor, head, chosen, origin=origin
    )
    params: dict[str, str | int] = {
        "type": annotation_type,
        "family": chosen.id,
        "component": component.id,
        "variant": extractor.variant.id,
        "extractor_fp": extractor.fingerprint,
        "views": extractor.views,
        "head": head,
    }
    if origin != TRAIN_ORIGIN:
        params["origin"] = origin
    twin = scheduler.find_active(LEARN, project_id, params)
    if twin is not None:  # the same learning is already waiting or running: follow it, do not queue it twice
        return twin
    if not store.missing(images.load(project_id)):
        return scheduler.submit(LEARN, run, project_id, params, lane=LIGHT)
    chained = {"learn_type": annotation_type, "learn_head": head}
    twin = scheduler.find_active(
        EMBED, project_id, {"extractor_fp": extractor.fingerprint, "views": extractor.views, **chained}
    )
    if twin is not None:  # its embedding is under way and queues the learning when it ends
        return twin
    after = partial(chain_learn, scheduler, project_id, params, run)
    return submit_embed(
        scheduler,
        images,
        components,
        devices,
        project_id,
        component_id,
        variant_id,
        device,
        consent,
        size,
        limits=limits,
        after=after,
        views=views,
        extra=chained,
    )
