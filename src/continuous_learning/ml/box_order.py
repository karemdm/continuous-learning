"""The "Most useful first" order of a type of boxes: farthest first from the examples, one image per group.

A detection version by example keeps the regions of every image it predicted in its region cache
(``cache/matching/<choice>/<image id>.npz``, ``ml/workers/det_matching.py``). The vector of an image is the
mean of its region vectors, normalised. The images nobody labelled are ordered by farthest-first traversal
(k-center greedy, ``ranking.spread_order``) from the vectors of the support, so the first ones look least
like the boxes already drawn. Measured offline (``tools/eval/detection/order.py``,
docs/models/detection.md): it
reached the mAP50 of 20 random images with 33 to 66% fewer images on the three datasets, where the
uncertainty of the boxes did not help.

Inside a group of near-duplicates only the first image keeps its place; the others follow after every group
had one. The images kept to measure are left out (the Label screen puts them last), and an image without
regions in the cache is left out too (it follows the ordered ones in import order).
"""

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from continuous_learning.labeling.classes.label_index import LabelEntry
from continuous_learning.ml.embeddings.ranking import VARIETY, spread_order


def image_vector(cache: Path, image_id: str) -> np.ndarray | None:
    """Give the vector of an image from its cached regions.

    Args:
        cache: the region cache folder of the version's choice.
        image_id: the image.

    Returns:
        The L2-normalised mean of its region vectors, or None without a cache file or regions.
    """
    path = cache / f"{image_id}.npz"
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as stored:
        vectors = stored["vectors"].astype(np.float32)
    if not len(vectors):
        return None
    mean = vectors.mean(axis=0)
    norm = float(np.linalg.norm(mean))
    return mean / norm if norm > 0 else None


def vectors_of(cache: Path, ids: Sequence[str]) -> tuple[list[str], np.ndarray]:
    """Read the vectors of some images, leaving out those without regions.

    Args:
        cache: the region cache folder.
        ids: the images.

    Returns:
        The images that have a vector and their vectors ``(n, dim)``.
    """
    found = [(image_id, vector) for image_id in ids if (vector := image_vector(cache, image_id)) is not None]
    if not found:
        return [], np.zeros((0, 0), dtype=np.float32)
    return [image_id for image_id, _ in found], np.stack([vector for _, vector in found]).astype(np.float32)


def one_per_group(order: Sequence[str], groups: Mapping[str, str]) -> list[str]:
    """Keep the first image of each near-duplicate group in place and move the others after.

    Args:
        order: image ids, most useful first.
        groups: the group of each image (an image without one is its own group).

    Returns:
        The same images, the first of each group first.
    """
    seen: set[str] = set()
    first: list[str] = []
    later: list[str] = []
    for image_id in order:
        group = groups.get(image_id, image_id)
        (later if group in seen else first).append(image_id)
        seen.add(group)
    return first + later


def box_order(
    cache: Path,
    targets: Sequence[str],
    support: Sequence[str],
    entries: Mapping[str, LabelEntry | None],
    groups: Mapping[str, str],
) -> list[tuple[str, str | None]]:
    """Order the images a detection version predicted, most useful first.

    Args:
        cache: the region cache folder of the version's choice.
        targets: the images nobody labelled that the version predicted.
        support: the images it learned from.
        entries: the label index entry of every image (the images kept to measure are left out).
        groups: the near-duplicate group of each image.

    Returns:
        ``(image id, reason)``, most useful first; every reason is ``variety``.
    """
    candidates = [
        image_id for image_id in targets if not ((entry := entries.get(image_id)) and entry.in_evaluation)
    ]
    ids, vectors = vectors_of(cache, candidates)
    if not ids:
        return []
    _, examples = vectors_of(cache, support)
    if examples.shape[0] and examples.shape[1] != vectors.shape[1]:
        examples = np.zeros((0, vectors.shape[1]), dtype=np.float32)
    rows = spread_order(vectors, examples.reshape(-1, vectors.shape[1]), limit=len(ids))
    return [(image_id, VARIETY) for image_id in one_per_group([ids[int(row)] for row in rows], groups)]
