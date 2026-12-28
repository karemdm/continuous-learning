"""The ``text_search`` job: prepare what a search by text needs, once, on the lane of its device.

1. **Image embeddings.** The images of the project without an embedding of the backbone are embedded by the
   embed job's own code (``ml/embeddings/embed.py``, ``run_embed``: same cache, same worker, same weights), so
   a search never computes a second kind of image vector. These components keep the near-duplicate groups of
   the project as they are.
2. **Text tower.** Its checkpoint and tokenizer are downloaded when they are not cached, only with consent
   (``towers.py``, ``catalog/weights.py``).
3. **Text.** When the text was never encoded, ``ml/workers/text_tower.py`` encodes it and the vector is kept
   (``text_cache.py``), with the image projection of the network when it has one.

The ranking itself is read afterwards (``text_report.search``); the job result says what was done. A job for
the same project, backbone and text that is already waiting or running is followed instead of queued twice.
"""

import shutil
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np

from continuous_learning.core.download import DownloadCancelled
from continuous_learning.core.errors_ml import WeightsConsentRequired
from continuous_learning.core.job import Job
from continuous_learning.core.job_entry import JobContext
from continuous_learning.core.phases import download_progress
from continuous_learning.core.restart import Resume
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.storage import JsonObject
from continuous_learning.core.threads import cpu_threads
from continuous_learning.data.groups import DEFAULT_THRESHOLD
from continuous_learning.data.media.images import Images
from continuous_learning.ml.catalog.component_types import Component, Variant
from continuous_learning.ml.catalog.components import Components, check_installed
from continuous_learning.ml.catalog.weights import ensure_weights, missing_weights
from continuous_learning.ml.core.protocol import PROTOCOL_VERSION
from continuous_learning.ml.core.run_folder import run_dir
from continuous_learning.ml.core.runner import run_worker
from continuous_learning.ml.embeddings.embed import run_embed
from continuous_learning.ml.envs.devices import AUTO, CPU, DeviceProbe, resolve_device
from continuous_learning.ml.search.text_cache import clean_query, read_text_vector, write_text_vector
from continuous_learning.ml.search.text_report import Backbone, choose_backbone
from continuous_learning.ml.search.towers import TextTower, default_towers, text_parts
from continuous_learning.paths import WORKERS_DIR

TEXT_SEARCH = "text_search"
RESUME_TEXT = "search.text"  # how ``resume_text_search`` is named in the ``Resume`` of its job
WORKER = WORKERS_DIR / "text_tower.py"
OPERATION = "encode_text"
VECTORS_FILE = "text.npy"
HEAD_FILE = "head.npy"


def text_spec(
    job_id: str, tower: TextTower, device: str, files: list[Path | None], query: str, folder: Path
) -> JsonObject:
    """Write down what the text worker needs.

    Args:
        job_id: the job id.
        tower: the text tower.
        device: the device id.
        files: the cached checkpoint, then the tokenizer (None when the network has none).
        query: the cleaned text.
        folder: the run folder (it receives the vectors and the image projection).

    Returns:
        The spec.
    """
    checkpoint, tokenizer = files[0], files[1] if len(files) > 1 else None
    return {
        "protocol": PROTOCOL_VERSION,
        "job": job_id,
        "op": OPERATION,
        "family": f"text-{tower.component}",
        "family_version": 1,
        "worker": str(WORKER),
        "device": device,
        "threads": cpu_threads() if device == CPU else 0,
        "seed": 0,
        "params": {},
        "component": {
            "loader": tower.loader,
            "model": tower.model,
            "context": tower.context,
            "weights": None if checkpoint is None else str(checkpoint),
            "tokenizer": None if tokenizer is None else str(tokenizer),
        },
        "inputs": {"texts": [query], "vectors": str(folder / VECTORS_FILE), "head": str(folder / HEAD_FILE)},
    }


def require_consent(root: Path, parts: list[tuple[Component, Variant]], consent: bool) -> None:
    """Refuse a search that would download files the person did not agree to.

    One answer covers the image weights and the files of the text tower: the component once, the variants
    joined by `` + ``, the summed size and the licences.

    Args:
        root: the workspace.
        parts: the image weights, then the files of the text tower.
        consent: whether the person agreed to the downloads.

    Raises:
        WeightsConsentRequired: if a file must be downloaded and ``consent`` is false.
    """
    missing = missing_weights(root, parts)
    if consent or not missing:
        return
    raise WeightsConsentRequired(
        parts[0][0].id,
        " + ".join(variant.id for _, variant in missing),
        sum(variant.weights.bytes for _, variant in missing if variant.weights),
        ", ".join(dict.fromkeys(variant.weights.licence for _, variant in missing if variant.weights)),
    )


def encode_query(
    images: Images,
    components: Components,
    python: Path,
    backbone: Backbone,
    device: str,
    consent: bool,
    query: str,
    context: JobContext,
) -> bool:
    """Download the text tower when needed, encode the text and keep its vector.

    Args:
        images: the image store.
        components: the catalogue.
        python: the ML Python.
        backbone: the extractor and text tower.
        device: the device id.
        consent: whether the person agreed to download the files.
        query: the cleaned text.
        context: the job context.

    Returns:
        False when the job was cancelled.
    """
    root = images.projects.workspace.root
    progress = download_progress(context)
    try:
        files = [
            ensure_weights(root, component, variant, consent, progress, context.cancelled)
            for component, variant in text_parts(components, backbone.tower)
        ]
    except DownloadCancelled:
        return False
    folder = run_dir(root, context.job_id)
    folder.mkdir(parents=True, exist_ok=True)
    outcome = run_worker(
        python, text_spec(context.job_id, backbone.tower, device, files, query, folder), folder, context
    )
    if outcome.cancelled:
        return False
    vectors = np.load(folder / VECTORS_FILE, allow_pickle=False)
    head = np.load(folder / HEAD_FILE, allow_pickle=False) if (folder / HEAD_FILE).is_file() else None
    write_text_vector(root, backbone.tower, query, vectors[0], head)
    shutil.rmtree(folder, ignore_errors=True)
    return True


def run_text_search(
    images: Images,
    components: Components,
    python: Path,
    project_id: str,
    backbone: Backbone,
    device: str,
    consent: bool,
    query: str,
    context: JobContext,
) -> JsonObject:
    """Run the job (the function the scheduler calls).

    Args:
        images: the image store.
        components: the catalogue.
        python: the ML Python.
        project_id: the project.
        backbone: the extractor and text tower.
        device: the device id (also the lane).
        consent: whether the person agreed to download the files.
        query: the cleaned text.
        context: the job context.

    Returns:
        ``status`` (``done`` or ``cancelled``), ``component``, ``variant``, ``query``, ``embedded`` (images
        embedded by this job) and ``encoded`` (whether the text was encoded by this job).
    """
    result: JsonObject = {
        "status": "done",
        "component": backbone.tower.component,
        "variant": backbone.tower.variant,
        "query": query,
        "embedded": 0,
        "encoded": False,
    }
    embedded = run_embed(
        images,
        python,
        project_id,
        backbone.extractor,
        device,
        consent,
        DEFAULT_THRESHOLD,
        None,
        None,
        context,
    )
    result["embedded"] = embedded.get("embedded", 0)
    if embedded.get("cancelled"):
        return {**result, "status": "cancelled"}
    if read_text_vector(images.projects.workspace.root, backbone.tower, query) is None:
        if not encode_query(images, components, python, backbone, device, consent, query, context):
            return {**result, "status": "cancelled"}
        result["encoded"] = True
    return result


def submit_text_search(
    scheduler: Scheduler,
    images: Images,
    components: Components,
    devices: DeviceProbe,
    towers: tuple[TextTower, ...],
    project_id: str,
    query: str,
    component_id: str,
    variant_id: str | None = None,
    device: str = AUTO,
    consent: bool = False,
) -> Job:
    """Queue the job, or follow the one already waiting or running for the same search.

    Args:
        scheduler: the job queue.
        images: the image store.
        components: the catalogue.
        devices: the device probe.
        towers: the text towers.
        project_id: the project.
        query: the text.
        component_id: the component.
        variant_id: the variant, or None for the default of the device.
        device: ``auto`` or a device id.
        consent: whether the person agreed to download the files.

    Returns:
        The job; its ``device`` is the resolved device.

    Raises:
        ProjectNotFound: if the project does not exist.
        ComponentNotFound: if the component or variant does not exist or cannot search by text.
        DeviceUnavailable: if the device was not detected.
        MlPythonUnavailable: if the ML Python does not answer.
        ComponentNotInstalled: if the ML Python lacks a module of the image or the text tower.
        WeightsConsentRequired: if files must be downloaded and ``consent`` is false.
    """
    images.projects.get(project_id)
    probe = devices.get()
    resolved = resolve_device(device, probe)
    backbone = choose_backbone(components, towers, component_id, variant_id, resolved)
    component = backbone.extractor.component
    check_installed(component, probe)
    check_installed(replace(component, requires=backbone.tower.requires, extra=backbone.tower.extra), probe)
    parts = [(component, backbone.extractor.variant), *text_parts(components, backbone.tower)]
    require_consent(scheduler.workspace.root, parts, consent)
    cleaned = clean_query(query)
    params = {
        "component": component.id,
        "variant": backbone.extractor.variant.id,
        "device": resolved,
        "extractor_fp": backbone.extractor.fingerprint,
        "query": cleaned,
    }
    run = partial(
        run_text_search, images, components, devices.python, project_id, backbone, resolved, consent, cleaned
    )
    resume = Resume(
        RESUME_TEXT,
        {
            "project_id": project_id,
            "query": cleaned,
            "component_id": component_id,
            "variant_id": backbone.extractor.variant.id,
            "device": resolved,
            "consent": consent,
        },
    )
    return scheduler.submit_once(TEXT_SEARCH, run, project_id, params, lane=resolved, resume=resume)


def resume_text_search(
    scheduler: Scheduler,
    images: Images,
    components: Components,
    devices: DeviceProbe,
    *,
    project_id: str,
    query: str,
    component_id: str,
    variant_id: str,
    device: str,
    consent: bool,
) -> Job:
    """Make a text search again after a restart or a cancel, with the text towers of this run of the app.

    Args:
        scheduler: the job queue.
        images: the image store.
        components: the component catalogue.
        devices: the device probe.
        project_id: the project.
        query: the text searched for.
        component_id: the image component.
        variant_id: its variant.
        device: the device it ran on.
        consent: whether downloading the weights was allowed.

    Returns:
        The job, made again with its id (``Scheduler.remakes``).
    """
    return submit_text_search(
        scheduler,
        images,
        components,
        devices,
        default_towers(),
        project_id,
        query,
        component_id,
        variant_id,
        device,
        consent,
    )
