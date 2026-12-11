"""Choose which labelled images to keep aside to measure the models (the quick "reserve a share" action).

A person who labels by hand has no dataset to import, so the images kept to measure come from the images
already labelled. The draw is:

- **Random, stratified by class**: each class gives the same share of its images, so every class has
  something to be measured on. A class with one image keeps it to teach.
- **Always leaves examples**: at least one image of each class stays as an example.
- **Reproducible and independent of the order**: an image is ranked by a hash of the seed and its id, so the
  same labelled images give the same choice whatever the order they are listed in.
"""

import hashlib
from collections import defaultdict
from collections.abc import Iterable

SHARE_MIN = 5  # the same bounds as the share typed in the dialog
SHARE_MAX = 90
DEFAULT_SHARE = 20
NO_CLASS = (
    ""  # the stratum of an image that has no class (a box type image with no box, only marked complete)
)


def default_seed(project_id: str) -> int:
    """Give the seed of a project: the same for every draw, so drawing again gives the same images.

    Args:
        project_id: the project id.

    Returns:
        A 32-bit number derived from the id.
    """
    return int.from_bytes(hashlib.sha256(project_id.encode("utf-8")).digest()[:4], "big")


def _rank(seed: int, image_id: str) -> str:
    """Rank an image for the draw.

    Args:
        seed: the seed.
        image_id: the image id.

    Returns:
        A hex digest to sort by.
    """
    return hashlib.sha256(f"{seed}:{image_id}".encode()).hexdigest()


def share_count(size: int, percent: int) -> int:
    """Give how many images of a class of ``size`` images are reserved.

    Args:
        size: the images of the class.
        percent: the share, from ``SHARE_MIN`` to ``SHARE_MAX``.

    Returns:
        The share rounded to the nearest image, at least one when the class has two or more images, and never
        all of them.
    """
    if size < 2:
        return 0
    return min(size - 1, max(1, round(size * percent / 100)))


def choose_reserved(items: Iterable[tuple[str, str]], percent: int, seed: int) -> list[str]:
    """Decide which labelled images are reserved to measure.

    Args:
        items: ``(image_id, class_id)`` of each labelled image (each image once).
        percent: the share of each class to reserve.
        seed: the seed of the draw.

    Returns:
        The ids reserved, sorted: ``share_count`` of each class, drawn at random.
    """
    by_class: dict[str, list[str]] = defaultdict(list)
    for image_id, class_id in items:
        by_class[class_id].append(image_id)
    chosen: list[str] = []
    for members in by_class.values():
        ranked = sorted(members, key=lambda image_id: _rank(seed, image_id))
        chosen.extend(ranked[: share_count(len(members), percent)])
    return sorted(chosen)
