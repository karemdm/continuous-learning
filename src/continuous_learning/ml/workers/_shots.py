"""Which support images are the examples of a class, for the families that segment from a few examples.

A family in context (``sem-matching-seggpt``) or by matching (``sem-matching-gfsam``) shows each class a few
support images with their masks, the **shots**: the image with the largest region of the class first, then the
images that look most unlike the ones already chosen. The levels need each support image scored as if it were
not in the support, so the choice is made again without the image only when that changes it
(``left_out_prompts``). NumPy and Pillow only, so the choice is tested without torch.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image

THUMB = 16  # the side of the grey thumbnail that tells two support images apart
MAX_CANDIDATES = 300  # support images a class chooses its shots from (one more is kept, ``choose``)


@dataclass(frozen=True)
class Candidate:
    """A support image that can be a shot of a class.

    Attributes:
        image_id: the support image.
        image: what the family keeps of the image (the squashed pixels, or the path to read them again).
        mask: what the family keeps of the pixels of the class (a squashed mask, or its share of each patch).
        look: its thumbnail (``thumbnail``).
        area: the share of the image the class covers.
    """

    image_id: str
    image: Any
    mask: np.ndarray
    look: np.ndarray
    area: float


Candidates = dict[int, list[Candidate]]
Prompts = dict[int, list[tuple[Any, np.ndarray]]]


def thumbnail(image: Image.Image) -> np.ndarray:
    """Give a small grey picture that tells two images apart.

    Args:
        image: the picture.

    Returns:
        float32 ``(THUMB * THUMB,)`` with zero mean and unit length.
    """
    grey = np.asarray(image.convert("L").resize((THUMB, THUMB), Image.Resampling.BILINEAR), dtype=np.float32)
    flat = grey.reshape(-1) - float(grey.mean())
    norm = float(np.linalg.norm(flat))
    return flat / norm if norm > 0 else flat


def choose_shots(areas: list[float], looks: list[np.ndarray], shots: int) -> list[int]:
    """Choose the support images that become the shots of a class: a large region first, then the unlike.

    Args:
        areas: the share of each candidate image the class covers.
        looks: the thumbnail of each candidate (``thumbnail``).
        shots: how many to choose.

    Returns:
        The positions of the chosen candidates, the first being the one with the largest region (a tie goes
        to the earlier one).
    """
    chosen = [int(np.argmax(areas))]
    while len(chosen) < min(shots, len(areas)):
        rest = [number for number in range(len(areas)) if number not in chosen]
        likeness = [max(float(looks[number] @ looks[other]) for other in chosen) for number in rest]
        chosen.append(rest[int(np.argmin(likeness))])
    return chosen


def choose(
    pool: list[Candidate], shots: int, without: str | None = None, limit: int = MAX_CANDIDATES
) -> list[Candidate]:
    """Choose the shots of one class from its candidates, one support image left out when asked.

    The class chooses from its first ``limit`` candidates; the pool keeps one more, so that leaving one of
    those out gives the pool of a support without that image.

    Args:
        pool: the candidates of the class, in the order of the dataset view.
        shots: how many shots the class gets.
        without: the support image that may not be a shot, or None.
        limit: how many candidates the class chooses from.

    Returns:
        The candidates chosen; none when no candidate is left.
    """
    allowed = [item for item in pool if item.image_id != without][:limit]
    if not allowed:
        return []
    found = choose_shots([item.area for item in allowed], [item.look for item in allowed], shots)
    return [allowed[at] for at in found]


def pick_prompts(found: Candidates, shots: int, limit: int = MAX_CANDIDATES) -> Prompts:
    """Choose the shots of every class from its candidates.

    Args:
        found: class position to its candidates.
        shots: how many shots a class gets.
        limit: how many candidates a class chooses from.

    Returns:
        Class position to its ``[(image, mask)]`` shots (a class without a candidate has none).
    """
    prompts: Prompts = {}
    for position, pool in found.items():
        chosen = choose(pool, shots, limit=limit)
        if chosen:
            prompts[position] = [(item.image, item.mask) for item in chosen]
    return prompts


def left_out_prompts(
    found: Candidates, shots: int, prompts: Prompts, limit: int = MAX_CANDIDATES
) -> dict[str, Prompts]:
    """Choose the shots again without each support image whose leaving out changes them.

    The greedy choice (a large region first, then the unlike) keeps its picks when a candidate it did not pick
    is taken away, so a class chooses again only without an image it picked and, when it has more than
    ``limit`` candidates, without any image of its pool (leaving one out lets the next one in).

    Args:
        found: class position to its candidates.
        shots: how many shots a class gets.
        prompts: the shots of the whole support (``pick_prompts``).
        limit: how many candidates a class chooses from.

    Returns:
        Each support image whose shots differ, to the shots chosen without it (a class whose only candidate
        it was has none); any other support image keeps ``prompts``.
    """
    changed: dict[str, Prompts] = {}
    for position, pool in found.items():
        picks = [item.image_id for item in choose(pool, shots, limit=limit)]
        full = len(pool) > limit
        for item in pool[:limit]:
            if not full and item.image_id not in picks:
                continue
            again = choose(pool, shots, item.image_id, limit)
            if [other.image_id for other in again] == picks:
                continue
            entry = changed.setdefault(item.image_id, dict(prompts))
            if again:
                entry[position] = [(other.image, other.mask) for other in again]
            else:
                entry.pop(position, None)
    return changed
