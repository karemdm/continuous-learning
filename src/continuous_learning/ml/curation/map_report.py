"""The similarity map as the interface reads it: points, clusters and roles, in the scope asked.

The coordinates and clusters come from the stored map when it is up to date (``map_store.py``). Otherwise the
answer is the instant PCA layout of the same embeddings, with its clusters, and says so (``fresh`` false,
``method`` ``pca``); that layout and its clusters are stored (``INSTANT`` in ``map_store.py``) and remembered
in memory per set of images and clustering, so they are made once per change, not on every start; the embed
job makes them when it ends, so a request does not cluster. The scope is
a filter over the same coordinates: all images, or the images of one task. The class of an image kept to
measure is never given (the measure stays blind).
"""

import threading
from collections import OrderedDict
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from continuous_learning.core.storage import JsonObject
from continuous_learning.data.groups import load_groups
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.classes.constants import ROLE_TAUGHT, ROLE_UNLABELED
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.curation.clustering import NEEDS_SKLEARN, Choice, parse_label, read_choice
from continuous_learning.ml.curation.clusters import cluster
from continuous_learning.ml.curation.duplicates import members_of
from continuous_learning.ml.curation.map_store import (
    INSTANT,
    MIN_POINTS,
    Points,
    StoredMap,
    embedded_points,
    read_map,
    write_map,
)
from continuous_learning.ml.curation.projection import layout_2d, pca
from continuous_learning.projects.project_models import require_type
from continuous_learning.projects.tasks import Tasks

NOT_EMBEDDED = "not_embedded"
TOO_FEW = "too_few"
KEPT = 8  # layouts kept in memory

_GUARD = threading.Lock()
_LAYOUTS: "OrderedDict[str, tuple[np.ndarray, np.ndarray]]" = OrderedDict()


def stored_instant(project_dir: Path, points: Points, choice: Choice) -> tuple[np.ndarray, np.ndarray] | None:
    """Read the stored instant layout when it was made for the same embedded images and clustering.

    Args:
        project_dir: the project folder.
        points: the embedded images.
        choice: the clustering.

    Returns:
        The 2D coordinates and the cluster of each point, or None when it has to be made again.
    """
    stored = read_map(project_dir, points.extractor_fp, INSTANT)
    made_for = (points.key, points.ids, choice.label())
    if stored is None or (stored.key, stored.ids, stored.clustering) != made_for:
        return None
    return stored.xy, stored.cluster


def instant_layout(project_dir: Path, points: Points, choice: Choice) -> tuple[np.ndarray, np.ndarray]:
    """Lay the points out with PCA and cluster them with k-means, once per set of images and clustering.

    Args:
        project_dir: the project folder (the layout is stored there).
        points: the embedded images.
        choice: the clustering (``auto`` or ``kmeans``; the methods of scikit-learn wait for the map job).

    Returns:
        The 2D coordinates and the cluster of each point.
    """
    key = f"{points.key}:{choice.label()}"
    with _GUARD:
        kept = _LAYOUTS.get(key)
        if kept is not None:
            _LAYOUTS.move_to_end(key)
            return kept
    made = stored_instant(project_dir, points, choice)
    if made is None:
        reduced = pca(points.vectors)
        made = (layout_2d(reduced), cluster(reduced, choice.k))
        instant = StoredMap(points.key, points.ids, made[0], made[1], "pca", choice.label())
        write_map(project_dir, points.extractor_fp, instant, INSTANT)
    with _GUARD:
        _LAYOUTS[key] = made
        while len(_LAYOUTS) > KEPT:
            _LAYOUTS.popitem(last=False)
    return made


def cluster_summaries(
    clusters: Sequence[int], labels: Sequence[str | None], names: dict[str, str]
) -> list[JsonObject]:
    """Describe each cluster by its size and its dominant class.

    Args:
        clusters: the cluster of each point.
        labels: the class id of each point (None for no class known).
        names: the class names by id.

    Returns:
        One entry per cluster: ``id``, ``size``, ``class`` (name of the dominant class, or None) and ``share``
        (the part of the labelled images of the cluster that have it).
    """
    found: dict[int, list[str | None]] = {}
    for number, label in zip(clusters, labels, strict=True):
        found.setdefault(int(number), []).append(label)
    out: list[JsonObject] = []
    for number in sorted(found):
        known = [item for item in found[number] if item is not None]
        top = max(set(known), key=known.count) if known else None
        out.append(
            {
                "id": number,
                "size": len(found[number]),
                "class": None if top is None else names.get(top, top),
                "share": round(known.count(top) / len(known), 3) if top is not None else None,
            }
        )
    return out


def pick_layout(
    project_dir: Path, points: Points, stored: StoredMap | None, wanted: Choice
) -> tuple[list[str], np.ndarray, np.ndarray, str, Choice]:
    """Give the layout to show: the stored map when it is up to date, else the instant PCA layout.

    Args:
        project_dir: the project folder.
        points: the embedded images.
        stored: the stored map when it is made for these images, else None.
        wanted: the clustering chosen (k-means stands in for HDBSCAN and Ward until the map job runs them).

    Returns:
        The ids, the 2D coordinates, the clusters, the layout method and the clustering of the clusters.
    """
    if stored is not None:
        return stored.ids, stored.xy, stored.cluster, stored.method, parse_label(stored.clustering)
    shown = instant_choice(wanted)
    xy, clusters = instant_layout(project_dir, points, shown)
    return points.ids, xy, clusters, "pca", shown


def instant_choice(wanted: Choice) -> Choice:
    """Give the clustering of the instant layout: the one chosen, or k-means when it needs the map job.

    Args:
        wanted: the clustering chosen.

    Returns:
        ``wanted``, or the default (``auto``) for HDBSCAN and Ward.
    """
    return Choice() if wanted.method in NEEDS_SKLEARN else wanted


def warm_instant(images: Images, project_id: str) -> None:
    """Store the instant layout of the embedded images now, so that reading the map later does not cluster.

    Meant for a job (the embed job calls it): the clusters of a big project take seconds of CPU, which a
    request must not spend. Nothing is made while the images are too few or not embedded.

    Args:
        images: the image store.
        project_id: the project.
    """
    points = embedded_points(images, project_id)
    if points is not None and len(points.ids) >= MIN_POINTS:
        folder = images.projects.path_of(project_id)
        instant_layout(folder, points, instant_choice(read_choice(folder)))


def cluster_members(images: Images, project_id: str, annotation_type: str, cluster_number: int) -> set[str]:
    """Give the images of one cluster of the map, reading only its layout (no roles, groups or tasks).

    Args:
        images: the image store.
        project_id: the project.
        annotation_type: the annotation type (the project must have it).
        cluster_number: the cluster, as ``build_map`` numbers it.

    Returns:
        The image ids; empty while the images are not embedded or are too few.

    Raises:
        ProjectNotFound: if there is no such project.
        TypeNotFound: if the project does not have the annotation type.
    """
    project_dir = images.projects.path_of(project_id)
    require_type(images.projects.get(project_id), annotation_type)
    points = embedded_points(images, project_id)
    if points is None or len(points.ids) < MIN_POINTS:
        return set()
    stored = read_map(project_dir, points.extractor_fp)
    fresh = stored is not None and stored.key == points.key
    wanted = read_choice(project_dir)
    ids, _, clusters, _, _ = pick_layout(project_dir, points, stored if fresh else None, wanted)
    return {item for item, number in zip(ids, clusters, strict=False) if int(number) == cluster_number}


def no_map_reason(images: Images, project_id: str, points: Points | None) -> str:
    """Tell why a project has no map yet.

    The project itself counts, not only its embedded images: clearing the embeddings cache keeps the groups of
    the project, so a project of many images may have none embedded and must be offered the embedding again.

    Args:
        images: the image store.
        project_id: the project.
        points: its embedded images, None before the first embed.

    Returns:
        ``too_few`` when the project has fewer images than a map needs, else ``not_embedded``.
    """
    if points is not None and len(images.active(project_id)) < MIN_POINTS:
        return TOO_FEW
    return NOT_EMBEDDED


def build_map(
    images: Images,
    labels: Labels,
    tasks: Tasks,
    project_id: str,
    annotation_type: str,
    task: int | None = None,
    umap_installed: bool = False,
    sklearn_installed: bool = False,
) -> JsonObject:
    """Give the points of the similarity map of a project in a scope.

    Args:
        images: the image store.
        labels: the label store.
        tasks: the task store.
        project_id: the project.
        annotation_type: the annotation type whose labels give the roles and classes.
        task: only the images of this task, or None for all.
        umap_installed: whether the ML Python has ``umap-learn`` (the screen offers to install it if not).
        sklearn_installed: whether the ML Python has scikit-learn (HDBSCAN and Ward can be chosen).

    Returns:
        ``ready``, ``reason`` (``not_embedded`` or ``too_few``), ``umap`` (``installed``, and ``installable``
        by ``POST /api/ml/install-extra``), ``method`` (``umap`` or ``pca``), ``layout`` (its name, kept by a
        region), ``fresh`` (the map is made for the images embedded now), ``clustering`` (``method`` and
        ``k`` of the clusters shown, ``chosen`` (the same for the method chosen) and ``sklearn`` (HDBSCAN and
        Ward can run)), ``count`` (the embedded images of the scope on the map), ``total`` (all the images of
        the scope, so the screen can say how many have no embedding yet) and, in columns of equal
        length, ``ids``,
        ``x``, ``y``, ``cluster``, ``role`` (``taught``, ``measure``, ``in_progress`` or ``unlabeled``),
        ``label`` (class id of a taught image), ``task`` and ``group`` (the duplicate group of an image
        that has copies); then ``clusters`` (see ``cluster_summaries``).

    Raises:
        ProjectNotFound: if there is no such project.
        TypeNotFound: if the project does not have the annotation type.
        TaskNotFound: if ``task`` is not a task of the project.
    """
    project = images.projects.get(project_id)
    require_type(project, annotation_type)
    scope = None if task is None else set(tasks.get(project_id, task).images)
    answer: JsonObject = {
        "ready": False,
        "reason": None,
        "method": None,
        "fresh": False,
        "count": 0,
        "umap": {"installed": umap_installed, "installable": not umap_installed},
    }
    project_dir = images.projects.path_of(project_id)
    wanted = read_choice(project_dir)
    points = embedded_points(images, project_id)
    if points is None or len(points.ids) < MIN_POINTS:
        answer["reason"] = no_map_reason(images, project_id, points)
        return answer
    stored = read_map(project_dir, points.extractor_fp)
    fresh = stored is not None and stored.key == points.key
    ids, xy, clusters, method, shown = pick_layout(project_dir, points, stored if fresh else None, wanted)
    layout = f"{points.key}:{method}"
    keep = [row for row, item in enumerate(ids) if scope is None or item in scope]
    roles = labels.roles(project_id, annotation_type)
    _, page = labels.list_images(project_id, "labeled", 0, max(1, len(ids)), annotation_type=annotation_type)
    classes = {item.id: entry.class_id for item, entry in page if entry is not None}
    groups = load_groups(project_dir)
    by_image = {} if groups is None else groups.by_image
    copies = {key for group in members_of(by_image).values() if len(group) > 1 for key in group}
    member = tasks.membership(project_id)
    chosen = [ids[row] for row in keep]
    active = set(images.active(project_id))
    role = [roles.get(item, ROLE_UNLABELED) for item in chosen]
    label = [classes.get(item) if roles.get(item) == ROLE_TAUGHT else None for item in chosen]
    names = {item.id: item.name for item in project.classes_of(annotation_type)}
    picked = [int(clusters[row]) for row in keep]
    answer.update(
        ready=True,
        method=method,
        layout=layout,
        fresh=fresh,
        clustering={**shown.as_json(), "chosen": wanted.as_json(), "sklearn": sklearn_installed},
        count=len(chosen),
        total=len(active if scope is None else active & scope),
        ids=chosen,
        x=[round(float(xy[row, 0]), 4) for row in keep],
        y=[round(float(xy[row, 1]), 4) for row in keep],
        cluster=picked,
        role=role,
        label=label,
        task=[member.get(item) for item in chosen],
        group=[by_image[item] if item in copies else None for item in chosen],
        clusters=cluster_summaries(picked, label, names),
    )
    return answer
