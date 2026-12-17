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
3. **Head.** ``head_fit.fit`` picks prototype, ridge or k-NN by leave-one-out and calibrates the levels;
   each example is left out with its near-duplicate group (``groups.json``).
   When a person chose a Likely level in Evaluate, its target share right becomes the level of this version on
   its own images kept to measure (``ml/measure/likely_target.py``); without a level that reaches it, the
   version keeps its own.
4. **Measure.** The answers for the reference images (the ones no person has labelled) are compared with the
   reference classes: accuracy, macro-F1 and recall per class with a seeded group-bootstrap interval, or
   "not enough data" below the floor (``ml/measure/measure.py``). A reference image in the near-duplicate
   group of an example is left out and counted in ``similar_to_example``.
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
from collections import Counter
from collections.abc import Collection, Iterable, Iterator
from functools import partial
from typing import Any

import numpy as np

from continuous_learning.core.errors import AppError
from continuous_learning.core.errors_ml import NotEnoughExamples
from continuous_learning.core.job_entry import Run
from continuous_learning.core.phases import MEASURE, SUGGEST, WRITE, announce
from continuous_learning.core.scheduler import LIGHT, Job, JobContext, Scheduler
from continuous_learning.core.storage import JsonObject, utc_now
from continuous_learning.data.media.exclusions import excluded_in
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.classes.label_index import LabelEntry
from continuous_learning.labeling.classes.review import TOP_KEPT, shown_level_counts
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.catalog.components import Components
from continuous_learning.ml.core.groups import kept_apart, load_groups
from continuous_learning.ml.core.review_counts import held_back
from continuous_learning.ml.core.runner import Limits
from continuous_learning.ml.embeddings.embed import (
    DEFAULT_COMPONENT,
    EMBED,
    Extractor,
    choose_extractor,
    submit_embed,
)
from continuous_learning.ml.embeddings.embeddings import EmbeddingStore
from continuous_learning.ml.embeddings.head_fit import fit
from continuous_learning.ml.embeddings.heads import (
    HEAD_AUTO,
    MIN_CLASSES,
    MIN_PER_CLASS,
    Model,
    Predictions,
    head_arrays,
)
from continuous_learning.ml.embeddings.ranking import draws_of, most_useful_order, pool_of
from continuous_learning.ml.envs.devices import AUTO, CPU, DeviceProbe, resolve_device
from continuous_learning.ml.learning.memory_family import MemoryFamily
from continuous_learning.ml.learning.nothing_new import refuse_copy
from continuous_learning.ml.learning.run import LearnRun, learn_card, learn_result
from continuous_learning.ml.learning.state import learn_state
from continuous_learning.ml.measure.likely_target import classification_level
from continuous_learning.ml.measure.measure import measure
from continuous_learning.ml.versions.lineage import version_lineage
from continuous_learning.ml.versions.models import (
    check_ids,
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
from continuous_learning.projects.project_models import CLASSIFICATION

LEARN = "learn_and_suggest"
FAMILY_ID = "cls-memory-dinov2"  # the family of a learning that names none (Label, Data and older clients)
FAMILY_VERSION = 1
EVERYTHING = 10**9
READING = "reading"  # the steps of a learning from examples, written in its run log as ``step``
LEARNING = "learning"
MEASURING = "measuring"
WRITING = "writing"


def support_fingerprint(extractor_fp: str, support: dict[str, str], excluded: Iterable[str] = ()) -> str:
    """Fingerprint a support: the same examples, classes, extractor and excluded images give the same text.

    The excluded images are part of it, so a version records what it learned from: excluding or restoring an
    image makes the next learning another support. With no excluded image the text is the one it always was.

    Args:
        extractor_fp: the extractor fingerprint.
        support: image id to class id.
        excluded: the ids of the excluded images when it learned.

    Returns:
        The first 16 hex digits of a SHA-256.
    """
    parts: list[object] = [extractor_fp, sorted(support.items())]
    if excluded:
        parts.append(sorted(set(excluded)))
    text = json.dumps(parts, separators=(",", ":"))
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
    examples: Collection[str],
) -> JsonObject:
    """Measure a model on the reference images, leaving out the ones nearly the same as one of its examples.

    Args:
        model: the model.
        predictions: its answers for ``ids``.
        ids: the images with an embedding that nobody labelled.
        entries: the label index entry of every image.
        groups: the near-duplicate group of each image (an image without one is its own group).
        reference_total: how many images are in the reference (some may have no embedding).
        examples: the images the model learned from.

    Returns:
        The measure (see ``ml/measure/measure.py``) with ``without_embedding``, the reference images that
        could not be measured for lack of an embedding, and ``similar_to_example``, the reference images left
        out because their near-duplicate group holds an example (``ml/core/groups.kept_apart``).
    """
    kept, left_out = kept_apart(entries, examples, groups)
    rows, truth = reference_rows(ids, kept)
    answered = [model.classes[int(predictions.top[row])] for row in rows]
    levels = [predictions.level[row] for row in rows]
    group_ids = [groups.get(ids[row], ids[row]) for row in rows]
    result = measure(truth, answered, levels, group_ids)
    result["without_embedding"] = reference_total - left_out - len(rows)
    result["similar_to_example"] = left_out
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
    examples, so the order of every other image does not depend on them (the blind rule). Two images of each
    block are drawn at random (``ranking.draws_of`` of their ids), so the labels of a person who follows the
    order keep a sample of every kind of image and Likely stays reachable.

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
        draws=draws_of([ids[row] for row in rows]),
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
        context.progress(done, len(guesses), "items", SUGGEST)
        yield pair
    context.progress(len(guesses), len(guesses), "items", SUGGEST)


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
        "started": utc_now(),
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
        log.write(state=FAILED, finished=utc_now(), error=error.code)
        raise
    if result["cancelled"]:
        log.write(state=CANCELLED, finished=utc_now())
    else:
        log.write(state=DONE, finished=utc_now(), model=result["model"])
    return result


def read_examples(run: LearnRun) -> None:
    """Read the labelled examples that are embedded and refuse too few.

    Args:
        run: the state; it gets the support, its embeddings and the class counts.

    Raises:
        NotEnoughExamples: if fewer than two classes have two examples that are embedded.
    """
    run.support = run.labels.support(run.project_id, annotation_type=run.annotation_type)
    run.support_ids, run.vectors = run.store.load(list(run.support))
    run.support_classes = [run.support[image_id] for image_id in run.support_ids]
    run.counts = dict(Counter(run.support_classes))
    ready = sum(1 for count in run.counts.values() if count >= MIN_PER_CLASS)
    if ready < MIN_CLASSES:
        raise NotEnoughExamples(ready, MIN_CLASSES, MIN_PER_CLASS)


def predict_unlabelled(run: LearnRun) -> None:
    """Fit the head and answer for the images nobody labelled.

    Args:
        run: the state; it gets the head, the entries and the predictions.
    """
    run.log.write(step=LEARNING, support={"images": len(run.support_ids)})
    stored = load_groups(run.project_dir)
    near = {} if stored is None else stored.by_image
    groups = [near.get(image_id, image_id) for image_id in run.support_ids]
    run.model = fit(run.vectors, run.support_classes, run.head, groups)
    _, page = run.labels.list_images(
        run.project_id, "all", 0, EVERYTHING, annotation_type=run.annotation_type
    )
    run.entries = {record.id: entry for record, entry in page}
    todo = [image_id for image_id, entry in run.entries.items() if entry is None or entry.class_id is None]
    run.ids, run.targets = run.store.load(todo)
    run.predictions = (
        run.model.predict(run.targets)
        if run.ids
        else run.model.predict(np.zeros((0, run.vectors.shape[1]), np.float32))
    )


def measure_head(run: LearnRun) -> bool:
    """Sort the answers with the Likely level of the target chosen last, and measure the head on them.

    Args:
        run: the state; it gets the groups, the Likely level used (``ml/measure/likely_target.py``) and the
            measure.

    Returns:
        False when the job was cancelled.
    """
    run.log.write(step=MEASURING)
    announce(run.context, MEASURE)
    stored = load_groups(run.project_dir)
    run.by_image = {} if stored is None else stored.by_image
    reference_total = sum(1 for entry in run.entries.values() if entry is not None and entry.in_evaluation)
    found = (run.model, run.predictions, run.ids)
    run.model, run.predictions, run.likely_level = classification_level(
        run.project_dir, run.annotation_type, found, run.entries, run.by_image, run.support_ids
    )
    run.measured = measure_model(
        run.model, run.predictions, run.ids, run.entries, run.by_image, reference_total, run.support_ids
    )
    return not run.context.cancelled()


def make_guesses(run: LearnRun) -> None:
    """Reserve the number of the version and make the suggestions and the levels a person will see.

    Args:
        run: the state; it gets the number, the suggestions, the levels and the rejections.
    """
    entries = run.entries
    # images whose suggestion skips a class a person rejected (never one kept to measure: a count of those
    # would tell which images are in the reference)
    run.rejections = sum(
        1
        for image_id in run.ids
        if (entry := entries.get(image_id)) is not None and entry.rejected and not entry.in_evaluation
    )
    run.log.write(step=WRITING)
    announce(run.context, WRITE)
    run.number = reserve_number(run.project_dir)
    run.guesses = [
        (
            image_id,
            guess_of(
                row, run.predictions, run.support_ids, run.support_classes, run.number, run.context.job_id
            ),
        )
        for row, image_id in enumerate(run.ids)
    ]
    # the levels a person will see: after the rejections and their cap (the same count as the Label list), and
    # without the images kept to measure, whose suggestions Label hides (as the cards of boxes and regions do)
    shown = {image_id: guess for image_id, guess in run.guesses if not held_back(entries.get(image_id))}
    run.shown = len(shown)
    run.levels = shown_level_counts(
        shown,
        {image_id: entry.rejected for image_id, entry in entries.items() if entry is not None},
    )


def write_version(run: LearnRun) -> JsonObject:
    """Write the head, the card, the answers, the order and the suggestions of the version.

    Args:
        run: the state, after the suggestions were made.

    Returns:
        What ``run_learn`` returns.
    """
    project_dir, number = run.project_dir, run.number
    run.head_file = write_head(project_dir, number, head_arrays(run.model))
    run.support_fp = support_fingerprint(
        run.extractor.fingerprint,
        dict(zip(run.support_ids, run.support_classes, strict=True)),
        excluded_in(project_dir),
    )
    card = learn_card(run)
    card["lineage"] = version_lineage(None, [(run.extractor.component, run.extractor.variant)])
    write_card(project_dir, number, card, run.support_ids, check_ids(run.entries), run.entries)
    write_answers(project_dir, number, dict(run.guesses))
    ordered = useful_order(
        run.ids, run.targets, run.vectors, run.predictions, run.entries, run.by_image, number
    )
    write_order(project_dir, number, ordered)
    written = 0
    if writes_suggestions(project_dir, run.annotation_type, number):
        pairs = suggestions_of(run.guesses, run.context)
        written = run.labels.suggest_many(run.project_id, pairs, annotation_type=run.annotation_type)
    return learn_result(run, card, written)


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
    run = LearnRun(images, labels, project_id, annotation_type, extractor, head, family, context, log)
    read_examples(run)
    predict_unlabelled(run)
    if not measure_head(run):
        return {"cancelled": True}
    make_guesses(run)
    return write_version(run)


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
    again: bool = False,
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
        again: learn even when nothing changed since the newest version of the same family and head (a
            person's learning is refused otherwise, so it never adds a copy by mistake).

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
        NothingNew: if a person's learning without ``again`` would copy the newest version of its settings.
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
    if origin == TRAIN_ORIGIN and not again:
        project_dir = images.projects.path_of(project_id)
        support = labels.support(project_id, annotation_type=annotation_type)
        fingerprint = support_fingerprint(extractor.fingerprint, support, excluded_in(project_dir))
        refuse_copy(project_dir, annotation_type, chosen.id, head, fingerprint)
    if not store.missing(images.active(project_id)):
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
