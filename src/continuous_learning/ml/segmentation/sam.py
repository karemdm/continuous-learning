"""The ``ml_sam_encode`` job: encode the images of a project with SAM 2.1 into the embedding cache.

One job, on the lane of its device (one heavy job per device):

1. **Weights.** The weights of the variant are downloaded when they are not cached, only if the request gave
   ``consent`` (otherwise the request is refused before queueing with ``weights_consent_required``, which
   carries the size and the licence). See ``ml/catalog/weights.py``: only the pinned file of the component
   catalogue can be downloaded, and a SHA-256 mismatch deletes it.
2. **Missing images.** Only the images without an embedding in the cache (``ml/segmentation/sam_cache.py``)
go to the
   worker, so the second request on the same images and variant is a hit and runs no encoder. A job may name
   some images only (click-to-segment prepares the image on screen and the next one), encoded in that order.
3. **Worker.** The warm encoder of the server (``ml/segmentation/sam_helper.py``) encodes the images one
   request each, so the network loads once for the images opened one after the other; without it (a job
   made again after a restart) ``<ml_python> run.py spec.json`` runs ``workers/sam.py`` (``encode``). Each
   embedding is written straight into the cache.
4. **Ceiling.** The least recently used embeddings go until the cache is under its disk ceiling.

The run folder is ``<workspace>/runs/<job id>/``; it is removed when the job ends and kept after a failure for
its ``worker.log``.
"""

import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Protocol

from continuous_learning.core.download import DownloadCancelled
from continuous_learning.core.job import Job
from continuous_learning.core.job_entry import JobContext
from continuous_learning.core.phases import download_progress
from continuous_learning.core.restart import Resume
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.storage import JsonObject
from continuous_learning.core.threads import cpu_threads
from continuous_learning.data.media.images import Images
from continuous_learning.ml.catalog.component_types import Component, Variant
from continuous_learning.ml.catalog.components import Components, check_installed
from continuous_learning.ml.catalog.weights import ensure_weights, is_cached, require_consent
from continuous_learning.ml.core.protocol import PROTOCOL_VERSION
from continuous_learning.ml.core.run_folder import run_dir
from continuous_learning.ml.core.runner import Limits, run_worker
from continuous_learning.ml.embeddings.embed import project_inputs
from continuous_learning.ml.envs.devices import CPU, DeviceProbe, device_kind, resolve_device
from continuous_learning.ml.segmentation.sam_cache import (
    DEFAULT_CEILING,
    DEFAULT_PRECISION,
    PRECISIONS,
    SamCache,
)

SAM_ENCODE = "ml_sam_encode"
RESUME_ENCODE = "segmentation.sam_encode"  # how ``submit_encode`` is named in the ``Resume`` of its job
TWIN_KEYS = ("component", "variant", "device", "precision")  # equal in two encodings of the same network
OPERATION = "encode"
WARM_KEYS = ("encoded", "skipped", "cancelled", "seconds", "load_seconds", "images_per_second")
DEFAULT_COMPONENT = "sam21"
SEGMENTER = "segmenter"


class WarmEncoder(Protocol):
    """The warm encoder a job hands its images to (``SamHelpers`` of ``ml/segmentation/sam_helper.py``)."""

    def encode(
        self,
        python: Path,
        choice: "SamChoice",
        device: str,
        weights: Path | None,
        todo: list[dict[str, str]],
        context: JobContext,
    ) -> JsonObject:
        """Encode images into their embedding files.

        Args:
            python: the ML Python.
            choice: the component, variant and precision.
            device: the device id.
            weights: the cached weights file.
            todo: ``[{id, path, out}]`` in order.
            context: the job context.

        Returns:
            ``{encoded, skipped, cancelled, seconds, load_seconds, images_per_second}``.
        """
        ...


@dataclass(frozen=True)
class SamChoice:
    """What encodes the images of a job.

    Attributes:
        component: the component (a ``segmenter``).
        variant: the variant.
        precision: ``f32`` or ``f16`` (how the embeddings are stored).
    """

    component: Component
    variant: Variant
    precision: str


def choose(
    component: Component, variant_id: str | None, device: str, precision: str = DEFAULT_PRECISION
) -> SamChoice:
    """Choose the variant and the precision of a job.

    Args:
        component: the component.
        variant_id: the variant asked for, or None for the default of the device kind.
        device: the device id.
        precision: ``f32`` or ``f16``.

    Returns:
        The choice.

    Raises:
        ComponentNotFound: if the variant does not exist.
        ValueError: if the component is not a segmenter or the precision is not allowed.
    """
    if component.kind != SEGMENTER:
        raise ValueError(f"{component.id} is not a segmenter")
    if precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {PRECISIONS}, not {precision}")
    variant = component.variant(variant_id) if variant_id else component.default_variant(device_kind(device))
    return SamChoice(component, variant, precision)


def build_spec(
    job_id: str,
    choice: SamChoice,
    device: str,
    weights: Path | None,
    images: list[dict[str, str]],
    test: Mapping[str, Any] | None = None,
) -> JsonObject:
    """Write down everything the worker needs.

    Args:
        job_id: the job id.
        choice: the component, variant and precision.
        device: the device id.
        weights: the cached weights file, or None.
        images: ``[{id, path, out}]`` to encode (``out`` is where the embedding goes).
        test: knobs only the tests set (``fake``).

    Returns:
        The spec.
    """
    component, variant = choice.component, choice.variant
    spec: JsonObject = {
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
        "params": {"precision": choice.precision},
        "component": {
            "id": component.id,
            "model": variant.model,
            "size": component.preprocessing["size"],
            "weights": None if weights is None else str(weights),
        },
        "inputs": {"images": images},
        "out_dir": "out",
    }
    if test:
        spec["test"] = dict(test)
    return spec


def chosen_inputs(images: Images, project_id: str, image_ids: Sequence[str] | None) -> list[dict[str, str]]:
    """List the images a job encodes.

    Args:
        images: the image store.
        project_id: the project.
        image_ids: only these images, in this order (unknown ids are left out); None for every image.

    Returns:
        ``[{id, path}]``.
    """
    inputs = project_inputs(images, project_id)
    if image_ids is None:
        return inputs
    by_id = {item["id"]: item for item in inputs}
    return [by_id[image_id] for image_id in dict.fromkeys(image_ids) if image_id in by_id]


def run_encode(
    images: Images,
    python: Path,
    project_id: str,
    choice: SamChoice,
    device: str,
    consent: bool,
    ceiling: int,
    limits: Limits | None,
    test: Mapping[str, Any] | None,
    image_ids: Sequence[str] | None,
    warm: WarmEncoder | None,
    context: JobContext,
) -> JsonObject:
    """Run the job (the function the scheduler calls).

    Args:
        images: the image store.
        python: the ML Python.
        project_id: the project.
        choice: the component, variant and precision.
        device: the device id (also the lane).
        consent: whether the person agreed to download the weights.
        ceiling: the disk ceiling of the embedding cache, in bytes.
        limits: the watchdog times; None uses the defaults.
        test: knobs only the tests set.
        image_ids: only these images, in this order; None for every image of the project.
        warm: the warm encoder, or None to run a worker for this job only.
        context: the job context.

    Returns:
        ``{component, variant, precision, device, images, hits, missing, encoded, skipped, cancelled,
        evicted, seconds, load_seconds, images_per_second}``.
    """
    root = images.projects.workspace.root
    cache = SamCache(root, choice.component.id, choice.variant.id, choice.precision, ceiling)
    cache.prune()
    result: JsonObject = {
        "component": choice.component.id,
        "variant": choice.variant.id,
        "precision": choice.precision,
        "device": device,
        "encoded": 0,
        "skipped": [],
        "cancelled": False,
    }
    try:
        weights = ensure_weights(
            root,
            choice.component,
            choice.variant,
            consent,
            download_progress(context),
            context.cancelled,
        )
    except DownloadCancelled:
        return {**result, "cancelled": True}
    inputs = chosen_inputs(images, project_id, image_ids)
    missing = set(cache.missing(item["id"] for item in inputs))
    todo = [{**item, "out": str(cache.path_of(item["id"]))} for item in inputs if item["id"] in missing]
    for item in inputs:
        if item["id"] not in missing:
            cache.touch(item["id"])
    result.update(images=len(inputs), hits=len(inputs) - len(todo), missing=len(todo))
    if todo and not context.cancelled() and warm is not None:
        done = warm.encode(python, choice, device, weights, todo, context)
        result.update({key: done.get(key) for key in WARM_KEYS})
    elif todo and not context.cancelled():
        folder = run_dir(root, context.job_id)
        spec = build_spec(context.job_id, choice, device, weights, todo, test)
        outcome = run_worker(python, spec, folder, context, limits)
        shutil.rmtree(folder, ignore_errors=True)
        worker = outcome.result
        result.update(
            encoded=worker.get("encoded", 0),
            skipped=list(worker.get("skipped", [])),
            cancelled=outcome.cancelled,
            seconds=worker.get("seconds"),
            load_seconds=worker.get("load_seconds"),
            images_per_second=worker.get("images_per_second"),
        )
    else:
        result["cancelled"] = context.cancelled()
    result["evicted"] = cache.enforce_ceiling(item["id"] for item in inputs)
    return result


def encode_params(
    root: Path, choice: SamChoice, device: str, image_ids: Sequence[str] | None
) -> dict[str, Any]:
    """Describe an encoding job: the values the interface shows and that tell two encodings apart.

    Args:
        root: the workspace.
        choice: the network.
        device: the resolved device.
        image_ids: the images to encode, in order; None for every image of the project.

    Returns:
        ``component``, ``variant``, ``device`` and ``precision`` (``TWIN_KEYS``), ``download`` (whether the
        weights are not cached yet) and ``images`` (comma-separated) when only some images are encoded.
    """
    params: dict[str, Any] = {
        "component": choice.component.id,
        "variant": choice.variant.id,
        "device": device,
        "precision": choice.precision,
        "download": not is_cached(root, choice.component, choice.variant),
    }
    if image_ids is not None:
        params["images"] = ",".join(dict.fromkeys(image_ids))
    return params


def covers(image_ids: Sequence[str] | None, job: Job) -> bool:
    """Tell whether an encoding of the same network computes the images asked for.

    Args:
        image_ids: the images asked for; None for every image of the project.
        job: the encoding job.

    Returns:
        True when the job encodes every image of the project, or at least the images asked for.
    """
    listed = job.params.get("images")
    return listed is None or (image_ids is not None and set(image_ids) <= set(str(listed).split(",")))


def submit_encode(
    scheduler: Scheduler,
    images: Images,
    components: Components,
    devices: DeviceProbe,
    project_id: str,
    component_id: str = DEFAULT_COMPONENT,
    variant_id: str | None = None,
    device: str = "auto",
    consent: bool = False,
    precision: str = DEFAULT_PRECISION,
    ceiling: int = DEFAULT_CEILING,
    limits: Limits | None = None,
    test: Mapping[str, Any] | None = None,
    image_ids: Sequence[str] | None = None,
    warm: WarmEncoder | None = None,
) -> Job:
    """Queue the encoding of a project on the lane of its device, before the batch jobs queued there.

    Args:
        scheduler: the job queue.
        images: the image store.
        components: the component catalogue.
        devices: the device probe of the ML Python.
        project_id: the project.
        component_id: the component (a ``segmenter``).
        variant_id: the variant, or None for the default of the device.
        device: ``auto`` or a device id.
        consent: whether the person agreed to download the weights.
        precision: ``f16`` (half the disk) or ``f32``.
        ceiling: the disk ceiling of the embedding cache, in bytes.
        limits: the watchdog times; None uses the defaults.
        test: knobs only the tests set.
        image_ids: only these images, in this order; None for every image of the project.
        warm: the warm encoder that keeps the network loaded between jobs; None runs a worker per job.

    Returns:
        The queued job, or the encoding of the same network already waiting or running that ``covers`` the
        images; its ``device`` is the resolved device.

    Raises:
        ProjectNotFound: if the project does not exist.
        ComponentNotFound: if the component or the variant does not exist.
        DeviceUnavailable: if the device was not detected.
        MlPythonUnavailable: if the ML Python does not answer.
        ComponentNotInstalled: if the ML Python lacks a module of the component (the answer names the ``sam``
            extra to install).
        WeightsConsentRequired: if the weights must be downloaded and ``consent`` is false.
        ValueError: if the component is not a segmenter or the precision is not allowed.
    """
    images.projects.get(project_id)
    component = components.get(component_id)
    probe = devices.get()
    resolved = resolve_device(device, probe)
    check_installed(component, probe)
    choice = choose(component, variant_id, resolved, precision)
    root = scheduler.workspace.root
    require_consent(root, component, choice.variant, consent)
    run = partial(
        run_encode,
        images,
        devices.python,
        project_id,
        choice,
        resolved,
        consent,
        ceiling,
        limits,
        test,
        image_ids,
        warm,
    )
    params = encode_params(root, choice, resolved, image_ids)
    resume = Resume(
        RESUME_ENCODE,
        {
            "project_id": project_id,
            "component_id": component_id,
            "variant_id": variant_id,
            "device": resolved,
            "consent": consent,
            "precision": precision,
            "ceiling": ceiling,
            "test": None if test is None else dict(test),
            "image_ids": None if image_ids is None else list(image_ids),
        },
    )
    return scheduler.submit_once(
        SAM_ENCODE,
        run,
        project_id,
        params,
        lane=resolved,
        resume=resume,
        first=True,  # a person waits at the click tool: it runs before the batch jobs queued on its device
        same={key: params[key] for key in TWIN_KEYS},
        covers=partial(covers, image_ids),
    )
