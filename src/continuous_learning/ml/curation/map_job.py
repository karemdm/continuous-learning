"""The map job: lay the embedded images of a project out in 2D and cluster them, once per change.

PCA to 50 dimensions (``projection.py``) feeds the clusters, by the method chosen for the project
(``clustering.py``: k-means in ``clusters.py``, or HDBSCAN and Ward in ``ml/workers/curation_cluster.py``,
which fall back to k-means with k chosen by silhouette when scikit-learn is missing) and, in a worker of the
ML Python, UMAP (``ml/workers/curation_umap.py``, cosine metric, a fixed seed). The UMAP worker starts first
and the clusters are made while it runs (most of its time is loading umap-learn). Without UMAP there,
or the worker fails, the PCA layout is stored instead and the map says ``pca``. When the stored map already
has a UMAP layout of the same embedded images, its coordinates are kept and only the clusters are made again
(a change of the clustering method does not change the layout). The result is written to
``<project>/curation/map-<extractor_fp>.npz`` (``map_store.py``). At least ``MIN_POINTS`` embedded images are
needed. The job runs in the light lane and follows one already active.
"""

from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from continuous_learning.core.errors import AppError
from continuous_learning.core.job import Job
from continuous_learning.core.job_entry import JobContext
from continuous_learning.core.scheduler import LIGHT, Scheduler
from continuous_learning.core.storage import JsonObject
from continuous_learning.data.media.images import Images
from continuous_learning.ml.core.protocol import PROTOCOL_VERSION
from continuous_learning.ml.core.run_folder import run_dir
from continuous_learning.ml.core.runner import run_worker
from continuous_learning.ml.curation.clustering import NEEDS_SKLEARN, Choice, min_cluster_size, read_choice
from continuous_learning.ml.curation.clusters import cluster, join_noise
from continuous_learning.ml.curation.map_store import (
    MIN_POINTS,
    Points,
    StoredMap,
    embedded_points,
    read_map,
    write_map,
)
from continuous_learning.ml.curation.projection import layout_2d, pca
from continuous_learning.ml.envs.devices import DeviceProbe
from continuous_learning.paths import WORKERS_DIR

MAP_JOB = "curation_map"
WORKER = WORKERS_DIR / "curation_umap.py"
FAMILY = "curation-umap"
CLUSTER_WORKER = WORKERS_DIR / "curation_cluster.py"
CLUSTER_FAMILY = "curation-cluster"
UMAP_FOLDER = "umap"  # the run folder of the UMAP worker, inside the one of the job: both workers run at once
N_NEIGHBORS = 15
MIN_DIST = 0.1


def scale_to_box(xy: np.ndarray) -> np.ndarray:
    """Centre coordinates and scale them into the box -1 to 1.

    Args:
        xy: ``(n, 2)``.

    Returns:
        float32 ``(n, 2)``.
    """
    centred = np.asarray(xy, dtype=np.float64) - np.asarray(xy, dtype=np.float64).mean(axis=0)
    scale = float(np.abs(centred).max()) if centred.size else 0.0
    return np.asarray(centred / scale if scale > 0 else centred, dtype=np.float32)


def umap_spec(job_id: str, folder: Path) -> JsonObject:
    """Write down what the UMAP worker needs.

    Args:
        job_id: the job id.
        folder: the run folder of the job (it holds ``vectors.npy``; ``UMAP_FOLDER`` receives ``coords.npy``).

    Returns:
        The spec.
    """
    return {
        "protocol": PROTOCOL_VERSION,
        "job": job_id,
        "op": "project",
        "family": FAMILY,
        "family_version": 1,
        "worker": str(WORKER),
        "device": "cpu",
        "threads": 0,
        "seed": 0,
        "params": {"n_neighbors": N_NEIGHBORS, "min_dist": MIN_DIST},
        "inputs": {
            "vectors": str(folder / "vectors.npy"),
            "coords": str(folder / UMAP_FOLDER / "coords.npy"),
        },
    }


def cluster_spec(job_id: str, folder: Path, choice: Choice, count: int) -> JsonObject:
    """Write down what the cluster worker needs.

    Args:
        job_id: the job id.
        folder: the run folder (it holds ``vectors.npy`` and receives ``labels.npy``).
        choice: the method (``hdbscan`` or ``ward``) and its k.
        count: the number of images.

    Returns:
        The spec.
    """
    params: JsonObject = {"method": choice.method, "k": choice.k, "min_cluster_size": min_cluster_size(count)}
    return {
        "protocol": PROTOCOL_VERSION,
        "job": job_id,
        "op": "cluster",
        "family": CLUSTER_FAMILY,
        "family_version": 1,
        "worker": str(CLUSTER_WORKER),
        "device": "cpu",
        "threads": 0,
        "seed": 0,
        "params": params,
        "inputs": {"vectors": str(folder / "vectors.npy"), "labels": str(folder / "labels.npy")},
    }


def cluster_points(
    reduced: np.ndarray, choice: Choice, python: Path, folder: Path, context: JobContext
) -> tuple[np.ndarray | None, Choice, str | None]:
    """Cluster the reduced embeddings by the method chosen, k-means when scikit-learn cannot run it.

    Args:
        reduced: ``(n, dim)``; already saved as ``vectors.npy`` in ``folder``.
        choice: the method chosen.
        python: the ML Python.
        folder: the run folder.
        context: the job context.

    Returns:
        The cluster of each point (None when the job was cancelled), the method used and why the choice
        was not used (an error code, or None).
    """
    if choice.method not in NEEDS_SKLEARN:
        return cluster(reduced, choice.k), choice, None
    try:
        outcome = run_worker(
            python, cluster_spec(context.job_id, folder, choice, len(reduced)), folder, context
        )
        if outcome.cancelled:
            return None, choice, None
        return join_noise(reduced, np.load(folder / "labels.npy", allow_pickle=False)), choice, None
    except (AppError, OSError, ValueError) as error:
        fallback = getattr(error, "code", type(error).__name__)  # scikit-learn missing or failed
    return cluster(reduced), Choice(), fallback


def kept_layout(project_dir: Path, points: Points) -> np.ndarray | None:
    """Give the UMAP coordinates of the stored map when they were made for the same embedded images.

    Args:
        project_dir: the project folder.
        points: the embedded images the map is made of now.

    Returns:
        float32 ``(n, 2)`` in the order of ``points.ids``, or None when UMAP has to run (no map, a PCA map,
        other images or another extractor).
    """
    stored = read_map(project_dir, points.extractor_fp)
    if stored is None or stored.method != "umap" or stored.key != points.key or stored.ids != points.ids:
        return None
    return stored.xy


def umap_layout(python: Path, folder: Path, context: JobContext) -> tuple[np.ndarray | None, str | None]:
    """Run UMAP in the ML Python on the reduced vectors saved in ``folder``, in its own run folder.

    Args:
        python: the ML Python.
        folder: the run folder of the job (it holds ``vectors.npy``).
        context: the job context.

    Returns:
        The coordinates in the box -1 to 1 and None, or None and why UMAP was not used (``cancelled`` when the
        job was cancelled).
    """
    own = folder / UMAP_FOLDER
    try:
        own.mkdir(exist_ok=True)
        outcome = run_worker(python, umap_spec(context.job_id, folder), own, context)
        if outcome.cancelled:
            return None, "cancelled"
        return scale_to_box(np.load(own / "coords.npy", allow_pickle=False)), None
    except (AppError, OSError, ValueError) as error:
        return None, getattr(error, "code", type(error).__name__)  # UMAP missing or failed


def run_map(images: Images, devices: DeviceProbe, project_id: str, context: JobContext) -> JsonObject:
    """Make the map of a project.

    Args:
        images: the image store.
        devices: the device probe (it gives the ML Python).
        project_id: the project.
        context: the job context.

    Returns:
        ``status`` (``done``, ``cancelled``, ``not_embedded`` or ``too_few``), and for a map ``method``
        (``umap`` or ``pca``), ``fallback`` (why UMAP was not used, or None), ``count``, ``clusters``,
        ``clustering`` (the method used, ``auto`` or ``kmeans:8`` for example) and ``clustering_fallback``
        (why the method chosen was not used, or None).
    """
    points = embedded_points(images, project_id)
    if points is None:
        return {"status": "not_embedded"}
    if len(points.ids) < MIN_POINTS:
        return {"status": "too_few", "count": len(points.ids)}
    reduced = pca(points.vectors)
    xy, method, fallback = layout_2d(reduced), "pca", None
    folder = run_dir(images.projects.workspace.root, context.job_id)
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "vectors.npy", reduced, allow_pickle=False)
    chosen = read_choice(images.projects.path_of(project_id))
    coords = kept_layout(images.projects.path_of(project_id), points)
    with ThreadPoolExecutor(1, thread_name_prefix="map-umap") as pool:
        layout = None if coords is not None else pool.submit(umap_layout, devices.python, folder, context)
        clusters, used, cluster_fallback = cluster_points(reduced, chosen, devices.python, folder, context)
        if layout is not None:
            coords, fallback = layout.result()
    if clusters is None or fallback == "cancelled":
        return {"status": "cancelled"}
    if coords is not None:
        xy, method = coords, "umap"
    write_map(
        images.projects.path_of(project_id),
        points.extractor_fp,
        StoredMap(points.key, points.ids, xy, clusters, method, used.label()),
    )
    return {
        "status": "done",
        "method": method,
        "fallback": fallback,
        "count": len(points.ids),
        "clusters": int(clusters.max()) + 1,
        "clustering": used.label(),
        "clustering_fallback": cluster_fallback,
    }


def submit_map(scheduler: Scheduler, images: Images, devices: DeviceProbe, project_id: str) -> Job:
    """Queue the map job, or follow the one that is already waiting or running.

    Args:
        scheduler: the job queue.
        images: the image store.
        devices: the device probe.
        project_id: the project.

    Returns:
        The job.

    Raises:
        ProjectNotFound: if there is no such project.
    """
    images.projects.get(project_id)
    run = partial(run_map, images, devices, project_id)
    return scheduler.submit_once(MAP_JOB, run, project_id, {}, lane=LIGHT)
