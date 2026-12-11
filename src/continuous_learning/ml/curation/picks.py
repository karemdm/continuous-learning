"""Diverse picks: which images to label next, by farthest-first on the stored embeddings (NumPy only).

Each pick is the candidate that is furthest (in cosine distance) from the images already taught and from the
picks made so far, so the first picks fill the gaps of the taught set and the next ones spread out. It works
before any model exists. The first round takes at most one image per near-duplicate group (the same rule as
the detection order), so a group of copies is not picked twice while other images are waiting; a second
round fills what is left when there are more picks wanted than groups.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from continuous_learning.ml.embeddings.heads import unit_rows


@dataclass(frozen=True)
class Pick:
    """An image to label next.

    Attributes:
        image_id: the image.
        distance: its cosine distance to the nearest taught image or earlier pick when it was picked
            (0 for a copy, up to 2); 1.0 when nothing was taught yet.
    """

    image_id: str
    distance: float


def centre_distance(x: np.ndarray) -> np.ndarray:
    """Give the distance of every row to the mean of all rows (where to start with nothing taught).

    Args:
        x: unit rows, ``(n, dim)``.

    Returns:
        ``(n,)`` cosine distances to the normalised mean.
    """
    centre = unit_rows(x.mean(axis=0, keepdims=True))
    return np.asarray(1.0 - x @ centre[0])


def farthest_first(
    ids: Sequence[str],
    vectors: np.ndarray,
    taught: np.ndarray,
    groups: Mapping[str, str],
    count: int,
) -> list[Pick]:
    """Pick the candidates that are furthest from the taught images and from each other.

    Args:
        ids: the candidate image ids, one per row of ``vectors``.
        vectors: float32 (n, dim) embeddings of the candidates.
        taught: float32 (m, dim) embeddings of the taught images (may be empty).
        groups: the near-duplicate group of each image (an image missing from it is its own group).
        count: how many to pick.

    Returns:
        Up to ``count`` picks in order; the first round has one image per group, the second the rest.
    """
    if not len(ids) or count <= 0:
        return []
    x = unit_rows(np.asarray(vectors, dtype=np.float64))
    if len(taught):
        nearest = 1.0 - (x @ unit_rows(np.asarray(taught, dtype=np.float64)).T).max(axis=1)
    else:
        nearest = centre_distance(x)
    first = not len(taught)
    picks: list[Pick] = []
    chosen: set[int] = set()
    used: set[str] = set()
    for second_round in (False, True):
        while len(picks) < count:
            blocked = np.array(
                [
                    index in chosen or (not second_round and groups.get(ids[index], ids[index]) in used)
                    for index in range(len(ids))
                ]
            )
            if blocked.all():
                break
            row = int(np.argmax(np.where(blocked, -np.inf, nearest)))
            picks.append(Pick(ids[row], 1.0 if first else float(nearest[row])))
            first = False
            chosen.add(row)
            used.add(groups.get(ids[row], ids[row]))
            nearest = np.minimum(nearest, 1.0 - x @ x[row])
    return picks
