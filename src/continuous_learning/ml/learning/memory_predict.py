"""Answer the images added after a version of examples with the head it stored, without a new version.

A version of examples keeps its head (``head.npz``: the support embeddings, their classes and the fitted
head) and the answers it gave when it learned. Images imported later have no answer from it. ``ml_predict``
on such a version embeds the images that have no embedding yet (``ml_embed`` first, with the extractor of the
card), then runs the stored head on the images nobody labelled that the version has not answered, adds those
answers to the version and, while it is current, writes them as suggestions. The labels, the examples and the
measure of the version do not change.

A version of a project with several classes per image keeps a head of one sigmoid per class instead
(``multi_head.MultiModel``): each new image gets the classes that reach their thresholds, with the Likely
level of the card, as when the version learned (``learn_multi.guess_of``).
"""

from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

from continuous_learning.core.job import Job
from continuous_learning.core.job_entry import JobContext
from continuous_learning.core.phases import SUGGEST, announce
from continuous_learning.core.restart import Resume
from continuous_learning.core.scheduler import LIGHT, Scheduler
from continuous_learning.core.storage import JsonObject
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.classes.review import LIKELY, UNCERTAIN, shown_level_counts
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.catalog.components import Components
from continuous_learning.ml.core.finetune_data import open_entries, rejected_by_image, unlabelled
from continuous_learning.ml.core.train_run import PREDICT
from continuous_learning.ml.embeddings.embed import EMBED, submit_embed
from continuous_learning.ml.embeddings.embeddings import EmbeddingStore
from continuous_learning.ml.embeddings.heads import Model
from continuous_learning.ml.embeddings.multi_head import MultiModel, is_multi_head, multi_from_arrays
from continuous_learning.ml.envs.devices import DeviceProbe
from continuous_learning.ml.learning.learn_answers import guess_of
from continuous_learning.ml.learning.learn_multi import guess_of as multi_guess
from continuous_learning.ml.learning.learn_multi import none_rejected
from continuous_learning.ml.learning.learn_resume import with_step
from continuous_learning.ml.versions.models import HEAD_FILE, read_support, version_dir
from continuous_learning.ml.versions.versions import read_answers, write_answers, writes_suggestions

HEAD = "head"  # the artefact kind of a version of examples: a head fitted on embeddings


def model_from_head(arrays: Any) -> Model:
    """Rebuild the head a version stored (``heads.head_arrays``) so it answers again.

    Args:
        arrays: the arrays of ``head.npz`` by name.

    Returns:
        The model; what only its learning knew (leave-one-out figures, the ridge ``lambda``) is left empty.
    """
    classes = tuple(str(name) for name in arrays["classes"])
    y = np.asarray(arrays["y"], dtype=np.int64)
    return Model(
        head=str(arrays["head"]),
        classes=classes,
        counts=tuple(int(count) for count in np.bincount(y, minlength=len(classes))),
        support=np.asarray(arrays["support"], dtype=np.float32),
        y=y,
        prototypes=np.asarray(arrays["prototypes"], dtype=np.float64),
        coef=np.asarray(arrays["coef"], dtype=np.float64),
        intercept=np.asarray(arrays["intercept"], dtype=np.float64),
        lam=None,
        k=int(arrays["k"]),
        margin_threshold=float(arrays["margin_threshold"]),
        distance_threshold=float(arrays["distance_threshold"]),
        loo_accuracy=None,
    )


def support_rows(model: Model, store: EmbeddingStore, examples: list[str]) -> list[str]:
    """Name the image of each support row of a stored head (the nearest examples a suggestion shows).

    The head keeps the vectors of its examples, not their ids; each row is the example whose cached vector is
    the most similar to it.

    Args:
        model: the stored head.
        store: the embeddings of the extractor of the version.
        examples: the ids of the images the version learned from.

    Returns:
        The image id of each support row ("" when no example of the version is embedded any more).
    """
    ids, vectors = store.load(examples)
    if not ids or vectors.shape[1] != model.support.shape[1]:
        return [""] * len(model.support)
    nearest = np.argmax(model.support @ vectors.T, axis=1)
    return [ids[int(row)] for row in nearest]


def head_answers(
    model: Model | MultiModel,
    store: EmbeddingStore,
    version: tuple[Path, int],
    ids: list[str],
    vectors: np.ndarray,
    run: str,
) -> dict[str, JsonObject]:
    """Answer some images with the head a version kept.

    Args:
        model: the head (``model_from_head``; ``multi_head.multi_from_arrays`` for several classes per image).
        store: the embeddings of the extractor of the version (the nearest examples a suggestion shows).
        version: the project folder and the number of the version.
        ids: the images.
        vectors: ``(len(ids), dim)`` their embeddings.
        run: the id of the job.

    Returns:
        Image id to its suggestion, as the version wrote them when it learned.
    """
    project_dir, number = version
    if isinstance(model, MultiModel):
        probability = model.probabilities(vectors)
        return {
            image_id: multi_guess(model, probability[row], number, run) for row, image_id in enumerate(ids)
        }
    predictions = model.predict(vectors)
    rows = support_rows(model, store, read_support(project_dir, number) or [])
    classes = [model.classes[int(index)] for index in model.y]
    return {
        image_id: guess_of(row, predictions, rows, classes, number, run) for row, image_id in enumerate(ids)
    }


def run_memory_predict(
    images: Images,
    labels: Labels,
    project_id: str,
    annotation_type: str,
    card: JsonObject,
    context: JobContext,
) -> JsonObject:
    """Answer the unlabelled images a version of examples has not answered (the function the scheduler calls).

    Args:
        images: the image store.
        labels: the label store.
        project_id: the project.
        annotation_type: the annotation type.
        card: the card of the version.
        context: the job context.

    Returns:
        ``{cancelled, model, predicted, suggested, levels, current}``; ``predicted`` counts the new answers,
        ``suggested`` is 0 when another version became current meanwhile.
    """
    project_dir = images.projects.path_of(project_id)
    number = int(card["number"])
    with np.load(version_dir(project_dir, number) / HEAD_FILE, allow_pickle=False) as arrays:
        model: Model | MultiModel = (
            multi_from_arrays(arrays, card["head"]) if is_multi_head(arrays) else model_from_head(arrays)
        )
    store = EmbeddingStore(images.projects.workspace.root, str(card["extractor"]["fingerprint"]))
    entries = open_entries(labels, project_id, annotation_type)
    answered = read_answers(project_dir, number) or {}
    ids, vectors = store.load([image_id for image_id in unlabelled(entries) if image_id not in answered])
    answers = head_answers(model, store, (project_dir, number), ids, vectors, context.job_id) if ids else {}
    if answers:
        write_answers(project_dir, number, {**answered, **answers})
    current = writes_suggestions(project_dir, annotation_type, number)
    written = 0
    if current and answers:
        announce(context, SUGGEST)
        written = labels.suggest_many(project_id, iter(answers.items()), annotation_type=annotation_type)
    multi = isinstance(model, MultiModel)
    none = none_rejected(labels, project_id, annotation_type, answers) if multi else set()
    levels = shown_level_counts(answers, rejected_by_image(entries), none)
    return {
        "cancelled": False,
        "model": number,
        "predicted": len(answers),
        "suggested": written,
        "levels": {level: levels.get(level, 0) for level in (LIKELY, UNCERTAIN)},
        "current": current,
    }


def chain_predict(
    scheduler: Scheduler,
    project_id: str,
    params: dict[str, Any],
    run: partial[JsonObject],
    resume: Resume,
    embedded: JsonObject,
) -> str:
    """Queue the answers when the embedding that came first has finished.

    Args:
        scheduler: the job queue.
        project_id: the project.
        params: what the interface shows about the job.
        run: the function of the prediction job (the context goes last).
        resume: how to make the prediction again after a restart or a cancel (its ``step`` is ``PREDICT``).
        embedded: the result of the embed job (unused: the prediction reads the cache).

    Returns:
        The id of the queued job, or of the same prediction already waiting or running.
    """
    del embedded
    return scheduler.submit_once(PREDICT, run, project_id, params, lane=LIGHT, resume=resume).id


def submit_memory_predict(
    scheduler: Scheduler,
    images: Images,
    labels: Labels,
    components: Components,
    devices: DeviceProbe,
    project_id: str,
    annotation_type: str,
    card: JsonObject,
    device: str,
    resume: Resume,
    step: str | None = None,
) -> Job:
    """Queue the answers of a version of examples for the images added after it; first their embedding.

    Args:
        scheduler: the job queue.
        images: the image store.
        labels: the label store.
        components: the component catalogue.
        devices: the device probe of the ML Python.
        project_id: the project.
        annotation_type: the annotation type.
        card: the card of the version (it must be the current one).
        device: ``auto`` or a device id (it only matters when images must be embedded).
        resume: how to make the prediction again after a restart or a cancel; the embedding and the
            prediction it queues get it with their own ``step``.
        step: for a prediction made again, the job it makes again: ``EMBED`` queues the embedding even when
            nothing is left to embed, ``PREDICT`` the answers; None chooses by the missing embeddings.

    Returns:
        The queued ``ml_predict`` job or, when some images have no embedding, the ``ml_embed`` job that
        queues it when it ends; the same job already waiting or running when there is one.
    """
    extractor: dict[str, Any] = card["extractor"]
    run = partial(run_memory_predict, images, labels, project_id, annotation_type, card)
    params = {"type": annotation_type, "model": int(card["number"]), "family": str(card["family"])}
    store = EmbeddingStore(scheduler.workspace.root, str(extractor["fingerprint"]))
    if step == PREDICT or (step is None and not store.missing(images.active(project_id))):
        return scheduler.submit_once(
            PREDICT, run, project_id, params, lane=LIGHT, resume=with_step(resume, PREDICT)
        )
    views = int(extractor.get("views", 1))
    chained: dict[str, str | int] = {"step_of": PREDICT, "model": int(card["number"])}
    return submit_embed(
        scheduler,
        images,
        components,
        devices,
        project_id,
        str(extractor["component"]),
        str(extractor["variant"]),
        device,
        size=extractor.get("size"),
        after=partial(chain_predict, scheduler, project_id, params, run, with_step(resume, PREDICT)),
        views=views,
        extra=chained,
        same={"extractor_fp": str(extractor["fingerprint"]), "views": views, **chained},
        resume=with_step(resume, EMBED),
    )
