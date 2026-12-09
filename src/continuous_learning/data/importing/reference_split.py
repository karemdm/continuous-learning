"""Choose which labels of an imported dataset teach and which are kept to measure.

A labelled import asks "What are these labels for?". Teaching from a few means ``per_class`` images of
each class become examples and every other labelled image becomes a reference label (see ``labels.py``).
The draw is:

- **Random, stratified by class**: each class gives the same number of examples (or all its images when it has
  fewer).
- **Spread over groups**: inside a class the draw takes one image of each group in turn, so examples do not
  all come from one group. The group of an image is its **near-duplicate group by embedding** when the
  project has one for it (``ml/core/groups.py``, written by the embed job), else its import folder
  (``group_of``). Folders are a poor group when a dataset's folders are its classes; embedding groups keep
  near-copies of one picture together whatever folder they sit in.
- **Reproducible and independent of the order**: an image is ranked by a hash of the seed and its id, so the
  same dataset gives the same examples whatever the order of the files, and importing it again keeps the
  choice. The seed is recorded in the result of the import.
"""

import hashlib
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

TEACH_SOME = "teach_some"  # N per class teach, the rest is kept to measure (the default)
MEASURE_ALL = "measure_all"  # every label is kept to measure
TEACH_ALL = "teach_all"  # every label teaches
PURPOSES: tuple[str, ...] = (TEACH_SOME, MEASURE_ALL, TEACH_ALL)
DEFAULT_PER_CLASS = 10
SEED_BYTES = 4
NEAR_PREFIX = "near:"  # a folder name never has a colon on Windows, and the ids are hex: no clash


@dataclass(frozen=True)
class Labelled:
    """An image of the import with the class its dataset gave it.

    Attributes:
        image_id: the image id.
        class_id: the class.
        group: the group of the image (``group_of``).
    """

    image_id: str
    class_id: str
    group: str


def group_of(image_id: str, folder: str, near: Mapping[str, str] | None) -> str:
    """Give the group an image is drawn in.

    Args:
        image_id: the image id.
        folder: the import folder of the image.
        near: the near-duplicate group of each image of the project, or None before the first embed job.

    Returns:
        ``near:<group id>`` when the image has a near-duplicate group, else the folder unchanged (so a project
        without embeddings draws exactly as before).
    """
    if near is not None and image_id in near:
        return NEAR_PREFIX + near[image_id]
    return folder


def default_seed(project_id: str) -> int:
    """Give the seed of a project: the same for every import, so importing again keeps the choice.

    Args:
        project_id: the project id.

    Returns:
        A 32-bit number derived from the id.
    """
    return int.from_bytes(hashlib.sha256(project_id.encode("utf-8")).digest()[:SEED_BYTES], "big")


def _rank(seed: int, text: str) -> str:
    """Rank a text for a draw (a hash, so the order does not depend on the order of the files).

    Args:
        seed: the seed.
        text: an image id or a group name.

    Returns:
        A hex digest to sort by.
    """
    return hashlib.sha256(f"{seed}:{text}".encode()).hexdigest()


def _draw(items: list[Labelled], count: int, seed: int) -> list[str]:
    """Draw ``count`` images of one class, one of each group in turn.

    Args:
        items: the images of the class.
        count: how many to draw.
        seed: the seed.

    Returns:
        The ids drawn.
    """
    groups: dict[str, list[str]] = defaultdict(list)
    for item in items:
        groups[item.group].append(item.image_id)
    queues = [
        sorted(ids, key=lambda image_id: _rank(seed, image_id))
        for _, ids in sorted(groups.items(), key=lambda pair: _rank(seed, pair[0]))
    ]
    chosen: list[str] = []
    depth = 0
    while len(chosen) < count and any(depth < len(queue) for queue in queues):
        for queue in queues:
            if depth < len(queue) and len(chosen) < count:
                chosen.append(queue[depth])
        depth += 1
    return chosen


def choose_taught(items: Iterable[Labelled], purpose: str, per_class: int, seed: int) -> set[str]:
    """Decide which images of an import teach.

    Args:
        items: the labelled images (each image once).
        purpose: ``teach_some``, ``measure_all`` or ``teach_all``.
        per_class: images per class that teach, for ``teach_some``.
        seed: the seed of the draw.

    Returns:
        The ids that teach: all of them for ``teach_all``, none for ``measure_all``, else ``per_class`` of
        each class (every image of a class that has fewer).
    """
    everyone = list(items)
    if purpose == TEACH_ALL:
        return {item.image_id for item in everyone}
    if purpose == MEASURE_ALL:
        return set()
    by_class: dict[str, list[Labelled]] = defaultdict(list)
    for item in everyone:
        by_class[item.class_id].append(item)
    taught: set[str] = set()
    for members in by_class.values():
        taught.update(_draw(members, per_class, seed))
    return taught
