"""The stored similarity map: ``<project>/curation/map-<extractor_fp>.npz``, and the points it is made of.

The file holds the ids, the 2D coordinates (box -1 to 1), the cluster of each point, how the layout was made
(``umap`` or ``pca``) and a ``key``: a hash of the extractor and of the set of embedded images. When an image
is embedded or removed, or the extractor changes, the key no longer matches and the map is out of date; the
scope of the map (all images, or one task) is a filter over the same coordinates, never another projection.
The instant PCA layout shown until the map job runs is kept the same way, in ``pca-<extractor_fp>.npz``, so it
is made once per change of the embedded images or of the clustering, not on every start of the server.
"""

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import numpy as np

from continuous_learning.core.storage import write_bytes
from continuous_learning.data.groups import load_groups
from continuous_learning.data.media.images import Images
from continuous_learning.ml.embeddings.embeddings import EmbeddingStore

MIN_POINTS = 20
CURATION_FOLDER = "curation"
MAP = "map"  # the map made by the map job
INSTANT = "pca"  # the instant PCA layout shown until then


@dataclass(frozen=True)
class StoredMap:
    """A map on disk.

    Attributes:
        key: the hash of the extractor and of the embedded images it was made for.
        ids: the image ids.
        xy: float32 ``(n, 2)``.
        cluster: the cluster of each image.
        method: ``umap`` or ``pca``.
        clustering: how the clusters were made (``Choice.label`` of ``clustering.py``: ``auto`` by default).
    """

    key: str
    ids: list[str]
    xy: np.ndarray
    cluster: np.ndarray
    method: str
    clustering: str = "auto"


@dataclass(frozen=True)
class Points:
    """The embedded images of a project, the ones the map is made of.

    Attributes:
        extractor_fp: the extractor of the embeddings.
        ids: the image ids (active images that have a vector).
        vectors: float32 ``(n, dim)``.
        key: the hash of the extractor and of the ids.
    """

    extractor_fp: str
    ids: list[str]
    vectors: np.ndarray
    key: str


def map_key(extractor_fp: str, ids: Sequence[str]) -> str:
    """Hash the extractor and the set of images a map is made for.

    Args:
        extractor_fp: the extractor.
        ids: the image ids (their order does not matter).

    Returns:
        A hex digest.
    """
    digest = hashlib.sha256(extractor_fp.encode("utf-8"))
    for image_id in sorted(ids):
        digest.update(b"|" + image_id.encode("ascii", "replace"))
    return digest.hexdigest()[:24]


def embedded_points(images: Images, project_id: str) -> Points | None:
    """Read the embeddings of the active images of a project (the extractor of its groups).

    Args:
        images: the image store.
        project_id: the project.

    Returns:
        The points, or None before the first embed.
    """
    groups = load_groups(images.projects.path_of(project_id))
    if groups is None:
        return None
    store = EmbeddingStore(images.projects.workspace.root, groups.extractor_fp)
    ids, vectors = store.load(list(images.active(project_id)))
    return Points(groups.extractor_fp, ids, vectors, map_key(groups.extractor_fp, ids))


def current_layout(images: Images, project_id: str) -> str | None:
    """Name the layout the map shows now, without reading any vector.

    The name is the key of the embedded images plus how the layout is made (``umap`` when the stored map is
    up to date, else ``pca``): it changes when images are embedded or removed, when the extractor changes and
    when UMAP replaces the PCA layout. A region records it, so it can tell whether it was drawn on it.

    Args:
        images: the image store.
        project_id: the project.

    Returns:
        ``<key>:<method>``, or None before the first embed.
    """
    groups = load_groups(images.projects.path_of(project_id))
    if groups is None:
        return None
    store = EmbeddingStore(images.projects.workspace.root, groups.extractor_fp)
    key = map_key(groups.extractor_fp, sorted(store.ids() & set(images.active(project_id))))
    stored = read_map(images.projects.path_of(project_id), groups.extractor_fp)
    return f"{key}:{stored.method if stored is not None and stored.key == key else 'pca'}"


def map_path(project_dir: Path, extractor_fp: str, kind: str = MAP) -> Path:
    """Give the file of the map of an extractor.

    Args:
        project_dir: the project folder.
        extractor_fp: the extractor.
        kind: ``MAP`` (the map job's) or ``INSTANT`` (the instant PCA layout).

    Returns:
        ``<project>/curation/<kind>-<extractor_fp>.npz``.
    """
    return project_dir / CURATION_FOLDER / f"{kind}-{extractor_fp}.npz"


def is_map_file(relative: Sequence[str]) -> bool:
    """Tell whether a file of a project is a stored map or instant layout (a cache: the app makes it again).

    Args:
        relative: the parts of its path inside the project folder.

    Returns:
        True for ``curation/map-<fp>.npz`` and ``curation/pca-<fp>.npz``.
    """
    if len(relative) != 2 or relative[0] != CURATION_FOLDER or not relative[1].endswith(".npz"):
        return False
    return relative[1].startswith((f"{MAP}-", f"{INSTANT}-"))


def write_map(project_dir: Path, extractor_fp: str, stored: StoredMap, kind: str = MAP) -> None:
    """Write a map (atomically).

    Args:
        project_dir: the project folder.
        extractor_fp: the extractor.
        stored: the map.
        kind: ``MAP`` or ``INSTANT``.
    """
    write_bytes(map_path(project_dir, extractor_fp, kind), lambda handle: save_map(handle, stored))


def save_map(handle: BinaryIO, stored: StoredMap) -> None:
    """Put a map in an open file.

    Args:
        handle: the file, open for binary writing.
        stored: the map.
    """
    np.savez(
        handle,
        key=np.array(stored.key),
        ids=np.array(stored.ids),
        xy=stored.xy.astype(np.float32),
        cluster=stored.cluster.astype(np.int64),
        method=np.array(stored.method),
        clustering=np.array(stored.clustering),
    )


def read_map(project_dir: Path, extractor_fp: str, kind: str = MAP) -> StoredMap | None:
    """Read the map of an extractor.

    Args:
        project_dir: the project folder.
        extractor_fp: the extractor.
        kind: ``MAP`` or ``INSTANT``.

    Returns:
        The map, or None when there is none or the file cannot be read.
    """
    path = map_path(project_dir, extractor_fp, kind)
    if not path.is_file():
        return None
    try:
        with np.load(path, allow_pickle=False) as data:
            return StoredMap(
                str(data["key"]),
                [str(item) for item in data["ids"]],
                np.asarray(data["xy"], dtype=np.float32),
                np.asarray(data["cluster"], dtype=np.int64),
                str(data["method"]),
                str(data["clustering"]) if "clustering" in data.files else "auto",
            )
    except (OSError, ValueError, KeyError):
        return None
