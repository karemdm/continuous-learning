"""The ``ml_embed`` job: embed the images of a project that are not cached yet, then group near-duplicates.

One job, on the lane of its device (one heavy job per device):

1. **Weights.** The weights of the component variant are downloaded when they are not cached, only if the
   request gave ``consent`` (otherwise the request is refused before queueing with
   ``weights_consent_required``, which carries the size and the licence). See ``ml/catalog/weights.py``.
2. **Missing images.** Only the images of the project (not the excluded ones) without a vector for this
   extractor are sent to the worker (``EmbeddingStore.missing``), so a second run after a cancel or a crash
   picks up where it stopped.
3. **Worker.** ``<ml_python> run.py spec.json`` runs the component's worker (``embed``); each ``segment``
   line is committed to the workspace cache at once, so half-done work survives a cancel or a crash.
4. **Groups.** The near-duplicate groups of the project are computed from every cached vector of its images
   (``data/groups.py``) and written to ``<project>/groups.json``; this also runs when nothing was missing.
   A component whose file says ``"near_duplicates": false`` (SigLIP 2: its embeddings are so close to each
   other that the threshold chosen on DINOv2 would join almost every image) leaves the groups as they are.

The run folder is ``<workspace>/runs/<job id>/``; it is removed when the job succeeds or is cancelled and kept
after a failure for its ``worker.log``.
"""

import shutil
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

from continuous_learning.core.download import DownloadCancelled
from continuous_learning.core.errors_ml import WorkerProtocol
from continuous_learning.core.job import Job
from continuous_learning.core.job_entry import JobContext
from continuous_learning.core.phases import download_progress
from continuous_learning.core.restart import Resume
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.storage import JsonObject
from continuous_learning.core.threads import cpu_threads
from continuous_learning.data.groups import (
    DEFAULT_THRESHOLD,
    Groups,
    load_groups,
    near_duplicate_groups,
    save_groups,
)
from continuous_learning.data.media.images import Images
from continuous_learning.ml.catalog.component_types import Component, Variant
from continuous_learning.ml.catalog.components import (
    Components,
    check_installed,
    extractor_description,
    extractor_fingerprint,
)
from continuous_learning.ml.catalog.weights import ensure_weights, is_cached, require_consent
from continuous_learning.ml.core.protocol import PROTOCOL_VERSION, SEGMENT, Message
from continuous_learning.ml.core.run_folder import run_dir
from continuous_learning.ml.core.runner import Context, Limits, run_worker
from continuous_learning.ml.curation.findings import write_findings
from continuous_learning.ml.curation.map_report import warm_instant
from continuous_learning.ml.embeddings.embeddings import EmbeddingStore
from continuous_learning.ml.envs.devices import CPU, DeviceProbe, device_kind, resolve_device

EMBED = "ml_embed"
RESUME_EMBED = "embeddings.embed"  # how ``submit_embed`` is named in the ``Resume`` of its job
OPERATION = "embed"
DEFAULT_COMPONENT = "dinov2"
# Called with the result of a finished embed job; returns the id of the job it queued, if any.
After = Callable[[JsonObject], str | None]
VIEWS: tuple[int, ...] = (1, 4, 8)  # plain, the 4 rotations, the 8 symmetries
TWIN_KEYS = ("extractor_fp", "views", "threshold")  # equal in two embeddings that ask for the same work
SEGMENT_BATCHES = 4  # a segment holds this many batches: progress and commits stay frequent


@dataclass(frozen=True)
class Extractor:
    """What computes the embeddings of a job: the component, its variant, the input size and the fingerprint.

    Attributes:
        component: the component.
        variant: the variant.
        size: the input size in pixels.
        description: what the fingerprint stands for.
        fingerprint: the extractor fingerprint.
        views: rotated views averaged per image (1: none; 4 or 8 for images without orientation).
    """

    component: Component
    variant: Variant
    size: int
    description: dict[str, Any]
    fingerprint: str
    views: int = 1


def choose_extractor(
    component: Component, variant_id: str | None, device: str, size: int | None = None, views: int = 1
) -> Extractor:
    """Choose the variant and the size of a job and fingerprint them.

    Args:
        component: the component.
        variant_id: the variant asked for, or None for the default of the device kind.
        device: the device id.
        size: the input size, or None for the component's default.
        views: 1 (the plain embedding), 4 (mean over the four rotations) or 8 (over the eight symmetries).

    Returns:
        The extractor.

    Raises:
        ComponentNotFound: if the variant does not exist.
        ValueError: if the size or the views are not allowed.
    """
    if views not in VIEWS:
        raise ValueError(f"views must be one of {VIEWS}, not {views}")
    variant = component.variant(variant_id) if variant_id else component.default_variant(device_kind(device))
    chosen = component.size_of(size, variant)
    description = extractor_description(component, variant, chosen, views)
    return Extractor(component, variant, chosen, description, extractor_fingerprint(description), views)


def build_spec(
    job_id: str,
    extractor: Extractor,
    device: str,
    weights: Path | None,
    images: list[dict[str, str]],
) -> JsonObject:
    """Write down everything the worker needs (no secrets, no project data besides the image paths).

    Args:
        job_id: the job id.
        extractor: the extractor.
        device: the device id.
        weights: the cached weights file, or None.
        images: ``[{id, path}]`` to embed.

    Returns:
        The spec.
    """
    component, variant = extractor.component, extractor.variant
    batch = variant.batch[device_kind(device)]
    return {
        "protocol": PROTOCOL_VERSION,
        "job": job_id,
        "op": OPERATION,
        "family": component.id,
        "family_version": component.version,
        "worker": str(component.worker),
        "variant": variant.id,
        "device": device,
        "threads": cpu_threads() if device == CPU else 0,
        "seed": 0,
        "params": {"batch_size": batch, "segment_size": batch * SEGMENT_BATCHES, "views": extractor.views},
        "component": {
            "id": component.id,
            "model": variant.model,
            "dim": variant.dim,
            "size": extractor.size,
            "mean": component.preprocessing["mean"],
            "std": component.preprocessing["std"],
            "interpolation": component.preprocessing["interpolation"],
            "decode_mode": component.preprocessing["decode_mode"],
            "resize": component.preprocessing["resize"],
            "token": component.output["token"],
            "config": component.variant_config(variant),
            "weights": None if weights is None else str(weights),
        },
        "inputs": {"images": images},
        "out_dir": "out",
    }


class SegmentSink:
    """Commits every segment a worker announces into the embedding cache.

    Args:
        store: the cache of the extractor.
        folder: the run folder (segment paths are relative to it and must stay inside it).
    """

    def __init__(self, store: EmbeddingStore, folder: Path) -> None:
        self.store = store
        self.folder = folder.resolve()
        self.committed = 0

    def __call__(self, message: Message) -> None:
        """Commit the segment of a ``segment`` line; other lines are ignored.

        Args:
            message: a protocol line.

        Raises:
            WorkerProtocol: if the files lie outside the run folder or are not a valid segment.
        """
        if message.type != SEGMENT:
            return
        vectors = (self.folder / str(message.fields["path"])).resolve()
        ids = (self.folder / str(message.fields["ids_path"])).resolve()
        if not vectors.is_relative_to(self.folder) or not ids.is_relative_to(self.folder):
            raise WorkerProtocol("segment outside the run folder")
        try:
            self.committed += self.store.adopt(vectors, ids)
        except ValueError as error:
            raise WorkerProtocol("a segment cannot be read") from error
        vectors.unlink(missing_ok=True)
        ids.unlink(missing_ok=True)


@dataclass(frozen=True)
class CachedCounted:
    """A job context that counts the images already in the store as done and kept.

    The worker embeds the missing images only; Activity then reads "120 of 200, 80 kept" for a project of 200
    images with 80 embedded before, never a smaller job.

    Attributes:
        context: the context of the job.
        cached: the images of the project the store already had.
    """

    context: Context
    cached: int

    def progress(
        self, done: int, total: int, unit: str = "items", phase: str | None = None, kept: int = 0
    ) -> None:
        """Report the work done, the cached images added to a step that counts images.

        Args:
            done: units done.
            total: units in all (0 while unknown).
            unit: what the units count.
            phase: the step the worker is in.
            kept: units of ``done`` an earlier attempt finished.
        """
        if total > 0 and unit == "items" and self.cached > 0:
            done, total, kept = done + self.cached, total + self.cached, kept + self.cached
        if kept > 0:
            self.context.progress(done, total, unit, phase, kept=kept)
        else:
            self.context.progress(done, total, unit, phase)

    def cancelled(self) -> bool:
        """Tell whether the job must stop.

        Returns:
            True after a cancel request.
        """
        return self.context.cancelled()


def project_inputs(images: Images, project_id: str) -> list[dict[str, str]]:
    """List the images of a project with the paths of their originals.

    Args:
        images: the image store.
        project_id: the project.

    Returns:
        ``[{id, path}]`` in import order.
    """
    return [
        {"id": record.id, "path": str(images.original_path(record.id, record.extension))}
        for record in images.active(project_id).values()
    ]


def compute_groups(
    images: Images, project_id: str, store: EmbeddingStore, threshold: float = DEFAULT_THRESHOLD
) -> Groups:
    """Group the near-duplicates of a project from the cached vectors and save them.

    Args:
        images: the image store.
        project_id: the project.
        store: the cache of the extractor.
        threshold: the cosine threshold.

    Returns:
        The groups written (images without a vector are left out).
    """
    ids, vectors = store.load(list(images.active(project_id)))  # an excluded image counts in no group
    by_image = near_duplicate_groups(ids, vectors, threshold) if ids else {}
    folder = images.projects.path_of(project_id)
    write_findings(folder, store.extractor_fp, threshold, ids, vectors, by_image)  # the findings of Curation
    return save_groups(folder, store.extractor_fp, threshold, by_image)


def run_embed(
    images: Images,
    python: Path,
    project_id: str,
    extractor: Extractor,
    device: str,
    consent: bool,
    threshold: float,
    limits: Limits | None,
    after: After | None,
    context: JobContext,
) -> JsonObject:
    """Run the job (the function the scheduler calls).

    Args:
        images: the image store.
        python: the ML Python.
        project_id: the project.
        extractor: the extractor.
        device: the device id (also the lane).
        consent: whether the person agreed to download the weights.
        threshold: the cosine threshold of the groups.
        limits: the watchdog times; None uses the defaults.
        after: called with the result when the job was not cancelled; the job it queues (its id is returned)
            is kept as ``next_job``, so a screen can follow the work that goes on after the embedding.
        context: the job context.

    Returns:
        ``{component, variant, extractor_fp, device, images, missing, embedded, skipped, cancelled, seconds,
        images_per_second, groups}`` and ``next_job`` when ``after`` queued one; ``groups`` is the summary of
        the groups of the project (None when a component that does not group found none). When it was not
        cancelled, the instant layout of the map is stored too.
    """
    root = images.projects.workspace.root
    store = EmbeddingStore(root, extractor.fingerprint)
    store.describe(extractor.description)
    store.prune()
    result: JsonObject = {
        "component": extractor.component.id,
        "variant": extractor.variant.id,
        "extractor_fp": extractor.fingerprint,
        "device": device,
        "embedded": 0,
        "skipped": [],
        "cancelled": False,
    }
    try:
        weights = ensure_weights(
            root,
            extractor.component,
            extractor.variant,
            consent,
            download_progress(context),
            context.cancelled,
        )
    except DownloadCancelled:
        return {**result, "cancelled": True}
    inputs = project_inputs(images, project_id)
    missing = set(store.missing(item["id"] for item in inputs))
    todo = [item for item in inputs if item["id"] in missing]
    result.update(images=len(inputs), missing=len(todo))
    if todo and not context.cancelled():
        folder = run_dir(root, context.job_id)
        sink = SegmentSink(store, folder)
        spec = build_spec(context.job_id, extractor, device, weights, todo)
        counted = CachedCounted(context, len(inputs) - len(todo))
        outcome = run_worker(python, spec, folder, counted, limits, sink)
        shutil.rmtree(folder, ignore_errors=True)
        worker = outcome.result
        result.update(
            embedded=sink.committed,
            skipped=list(worker.get("skipped", [])),
            cancelled=outcome.cancelled,
            seconds=worker.get("seconds"),
            load_seconds=worker.get("load_seconds"),
            images_per_second=worker.get("images_per_second"),
        )
    else:
        result["cancelled"] = context.cancelled()
    if extractor.component.near_duplicates:
        result["groups"] = compute_groups(images, project_id, store, threshold).summary()
    else:  # the threshold does not fit these embeddings: the groups of the project stay as they are
        kept = load_groups(images.projects.path_of(project_id))
        result["groups"] = None if kept is None else kept.summary()
    if not result["cancelled"]:
        warm_instant(images, project_id)  # the first read of the map finds its layout and clusters made
    if after is not None and not result["cancelled"]:
        result["next_job"] = after(result)
    return result


def submit_embed(
    scheduler: Scheduler,
    images: Images,
    components: Components,
    devices: DeviceProbe,
    project_id: str,
    component_id: str = DEFAULT_COMPONENT,
    variant_id: str | None = None,
    device: str = "auto",
    consent: bool = False,
    size: int | None = None,
    threshold: float = DEFAULT_THRESHOLD,
    limits: Limits | None = None,
    after: After | None = None,
    views: int = 1,
    extra: Mapping[str, str | int] | None = None,
    same: Mapping[str, object] | None = None,
    resume: Resume | None = None,
) -> Job:
    """Queue the embedding of a project on the lane of its device.

    Args:
        scheduler: the job queue.
        images: the image store.
        components: the component catalogue.
        devices: the device probe of the ML Python.
        project_id: the project.
        component_id: the component.
        variant_id: the variant, or None for the default of the device.
        device: ``auto`` or a device id.
        consent: whether the person agreed to download the weights.
        size: the input size, or None for the default.
        threshold: the cosine threshold of the near-duplicate groups.
        limits: the watchdog times; None uses the defaults.
        after: what to do when the embedding finished without a cancel (see ``run_embed``).
        views: 1, 4 or 8 rotated views averaged per image (see ``choose_extractor``).
        extra: more values for the ``params`` of the job (the learning that follows says so here).
        same: the values that identify the work: a job waiting or running with equal ones is given back
            instead of a new one (``Scheduler.submit_once``); None takes the extractor, the views and the
            threshold when there is no ``after`` and queues a new job when there is one.
        resume: how the job that queued the ``after`` makes the embedding again after a restart or a cancel
            (``after`` is not kept in ``queue.json``); None makes again the embedding alone when there is no
            ``after``, and nothing when there is one.

    Returns:
        The queued job (or the one given back); its ``device`` is the resolved device.

    Raises:
        ProjectNotFound: if the project does not exist.
        ComponentNotFound: if the component or the variant does not exist.
        DeviceUnavailable: if the device was not detected.
        MlPythonUnavailable: if the ML Python does not answer.
        ComponentNotInstalled: if the ML Python lacks a module of the component.
        WeightsConsentRequired: if the weights must be downloaded and ``consent`` is false.
        ValueError: if the size or the views are not allowed.
    """
    images.projects.get(project_id)
    component = components.get(component_id)
    probe = devices.get()
    resolved = resolve_device(device, probe)
    check_installed(component, probe)
    extractor = choose_extractor(component, variant_id, resolved, size, views)
    root = scheduler.workspace.root
    require_consent(root, component, extractor.variant, consent)
    run = partial(
        run_embed, images, devices.python, project_id, extractor, resolved, consent, threshold, limits, after
    )
    params = {
        "component": component.id,
        "variant": extractor.variant.id,
        "device": resolved,
        "extractor_fp": extractor.fingerprint,
        "views": extractor.views,
        "download": not is_cached(root, component, extractor.variant),
        **(extra or {}),
    }
    if after is None:
        params["threshold"] = str(threshold)  # the groups that follow the embedding tell two of them apart
        same = same or {key: params[key] for key in TWIN_KEYS}
        resume = resume or Resume(
            RESUME_EMBED,
            {
                "project_id": project_id,
                "component_id": component_id,
                "variant_id": variant_id,
                "device": resolved,
                "consent": consent,
                "size": size,
                "threshold": threshold,
                "views": views,
                "extra": dict(extra or {}),
            },
        )
    if same is None:
        return scheduler.submit(EMBED, run, project_id, params, lane=resolved, resume=resume)
    return scheduler.submit_once(EMBED, run, project_id, params, lane=resolved, resume=resume, same=same)
