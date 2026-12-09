"""The "Most useful first" order of a type of regions: the images with the most uncertain pixels first.

A version of regions (``produces: region_probs`` with ``provides_scores: true``) writes, for every image
nobody labelled, the probability of each class on a grid (``regions/<image id>.npz``), remapped by the family
so the threshold of each class falls at 0.5. The uncertainty of an image is the mean over its cells of
``1 - |2 p - 1|`` for the most likely class ``p``: 1 where the version is at its threshold, 0 where it is
sure. The images nobody labelled are ordered by it, highest first (reason ``unsure``). It is used only while
``segment.WRITES_ORDER`` is on: the offline replay (``tools/eval/segmentation/order.py``,
docs/models/segmentation.md)
found no steady saving against random order, so a version of regions keeps no order.

Inside a group of near-duplicates only the first image keeps its place; the others follow after every group
had one (``box_order.one_per_group``). The images kept to measure are left out (the Label screen puts them
last), and an image without a file is left out too (it follows the ordered ones in import order). A family
whose regions are hard masks keeps no order: its probabilities say nothing about doubt.
"""

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from continuous_learning.labeling.classes.label_index import LabelEntry
from continuous_learning.ml.detection.box_order import one_per_group
from continuous_learning.ml.embeddings.ranking import UNSURE
from continuous_learning.ml.segmentation.mask_predictions import read_regions


def uncertainty(probs: np.ndarray) -> float:
    """Give the uncertainty of an image from the probabilities of its classes.

    Args:
        probs: ``(classes, h, w)`` in 0 to 1, each class's threshold at 0.5.

    Returns:
        The mean over the cells of ``1 - |2 p - 1|`` for the most likely class, in 0 to 1 (0 without cells).
    """
    if not probs.size:
        return 0.0
    best = probs.astype(np.float64).max(axis=0)
    return float(np.mean(1.0 - np.abs(2.0 * best - 1.0)))


def region_order(
    folder: Path,
    targets: Sequence[str],
    classes: Sequence[str],
    entries: Mapping[str, LabelEntry | None],
    groups: Mapping[str, str],
) -> list[tuple[str, str | None]]:
    """Order the images a version of regions predicted, most uncertain first.

    Args:
        folder: the folder of the region files the worker wrote.
        targets: the images nobody labelled that the version predicted.
        classes: the class ids of the version.
        entries: the label index entry of every image (the images kept to measure are left out).
        groups: the near-duplicate group of each image.

    Returns:
        ``(image id, reason)``, most useful first; every reason is ``unsure``.

    Raises:
        WorkerProtocol: if a file breaks the format.
    """
    scored: list[tuple[float, int, str]] = []
    for position, image_id in enumerate(targets):
        entry = entries.get(image_id)
        path = folder / f"{image_id}.npz"
        if (entry and entry.in_evaluation) or not path.is_file():
            continue
        scored.append((-uncertainty(read_regions(path, classes).probs), position, image_id))
    ordered = [image_id for _, _, image_id in sorted(scored)]
    return [(image_id, UNSURE) for image_id in one_per_group(ordered, groups)]
