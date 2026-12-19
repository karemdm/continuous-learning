"""What a person reads about the suggested boxes of a scope before reviewing them: counts, steps and a sample.

The functions work on the pool of a scope: ``[(image_id, suggestions)]`` with the suggestions of kind ``box``
of every image pending review (``Labels.pending_box_suggestions``), or the suggestions of kind ``mask`` and
``region`` of the segmentation type (``Labels.pending_mask_suggestions``): both carry ``class``, ``bbox``,
``score`` and ``level``, so the same counts, steps and sample serve them. The suggested class of a whole
image (``Labels.pending_class_suggestions``) has no ``bbox``: it covers the image. Nothing here is a label
and nothing is written.

- ``summarize`` counts boxes and images per level and gives the ``thresholds`` of the slider of the Label
  screen: score cutoffs placed by *rank* of the scores of the scope, so every step of the slider adds a
  similar number of boxes. The first step is 0 (every suggestion).
- ``sample`` draws a seeded sample of the boxes of one level, class by class in turn, so a person can
  check a few boxes of every class before accepting the rest as they are.
- ``error_bound`` turns what the person found in the sample into the ``k`` of "up to about 1 in k may still be
  wrong" (rule of three, or the Wilson bound when a box was wrong). It is a bound, never "safe".
"""

import math
import random
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from continuous_learning.core.storage import JsonObject
from continuous_learning.labeling.classes.review import LIKELY, UNCERTAIN

LEVELS: tuple[str, ...] = (LIKELY, UNCERTAIN)
STEPS = 20  # the slider has this many positions above "everything"
SAMPLE_DEFAULT = 30  # a sample of 30 boxes bounds the error at about 1 in 10 when all are right
SAMPLE_MAX = 300
WILSON_Z = 1.96  # 95%

WHOLE_IMAGE = (0.0, 0.0, 1.0, 1.0)  # the ``bbox`` of the suggested class of a whole image

# The suggestions of a scope, ``[(image_id, suggestions)]``, as the summary and the sample read them
Pool = Sequence[tuple[str, Sequence[JsonObject]]]


@dataclass(frozen=True)
class BoxSummary:
    """The suggested boxes of a scope.

    Attributes:
        boxes: boxes per level.
        images: images that have at least one box of the level, per level.
        thresholds: the score cutoffs of the slider, ascending, starting at 0 (show every box).
    """

    boxes: dict[str, int]
    images: dict[str, int]
    thresholds: tuple[float, ...]


def rank_steps(scores: Sequence[float], steps: int = STEPS) -> tuple[float, ...]:
    """Place the cutoffs of the slider by rank of the scores, so each step hides a similar number of boxes.

    Args:
        scores: the score of every suggested box of the scope.
        steps: the number of cutoffs above 0.

    Returns:
        ``(0.0, ...)`` ascending and without repeats; just ``(0.0,)`` when there are no scores.
    """
    ordered = sorted(scores)
    cuts = {0.0}
    for number in range(1, steps + 1):
        if ordered:
            cuts.add(round(float(ordered[min(len(ordered) - 1, number * len(ordered) // (steps + 1))]), 4))
    return tuple(sorted(cuts))


def summarize(pool: Pool) -> BoxSummary:
    """Count the suggested boxes of a scope per level and place the steps of the slider.

    Args:
        pool: the suggested boxes of each image pending review.

    Returns:
        The counts and the thresholds.
    """
    boxes = dict.fromkeys(LEVELS, 0)
    images = dict.fromkeys(LEVELS, 0)
    scores: list[float] = []
    for _, suggestions in pool:
        seen: set[str] = set()
        for item in suggestions:
            level = str(item.get("level"))
            if level in boxes:
                boxes[level] += 1
                seen.add(level)
            scores.append(float(item.get("score") or 0.0))
        for level in seen:
            images[level] += 1
    return BoxSummary(boxes, images, rank_steps(scores))


def sample(pool: Pool, level: str, count: int, seed: int) -> list[JsonObject]:
    """Draw a seeded sample of the suggested boxes of one level, taking the classes in turn.

    The same pool, level, count and seed give the same sample, so a person can come back to it.

    Args:
        pool: the suggested boxes of each image pending review.
        level: ``likely`` or ``uncertain``.
        count: how many boxes at most.
        seed: the seed of the draw.

    Returns:
        ``[{image_id, id, kind, class_id, bbox, level}]``, at most ``count`` (fewer when the scope has fewer).
    """
    by_class: dict[str, list[JsonObject]] = defaultdict(list)
    for image_id, suggestions in pool:
        for item in suggestions:
            if item.get("level") == level:
                by_class[str(item["class"])].append(
                    {
                        "image_id": image_id,
                        "id": str(item["id"]),
                        "kind": str(item.get("kind", "box")),
                        "class_id": str(item["class"]),
                        "bbox": [float(value) for value in item.get("bbox", WHOLE_IMAGE)],
                        "level": level,
                    }
                )
    chance = random.Random(seed)
    queues = [by_class[name] for name in sorted(by_class)]
    for queue in queues:
        chance.shuffle(queue)
    chosen: list[JsonObject] = []
    while len(chosen) < count and any(queues):
        for queue in queues:
            if queue and len(chosen) < count:
                chosen.append(queue.pop())
    return chosen


def error_bound(checked: int, wrong: int) -> int | None:
    """Say how rare the wrong boxes of a batch still are after a person checked a sample of it.

    With no wrong box in the sample the bound is the rule of three (``3 / checked``); with one or more it is
    the Wilson 95% upper bound of the share. The answer is the ``k`` of "up to about 1 in k may still be
    wrong", rounded down to a whole number (a tiny tolerance keeps exact results such as
    10.0 from falling to 9), so the claim never promises a rarer error than the bound allows.

    Args:
        checked: how many boxes the person checked.
        wrong: how many of them were wrong (at most ``checked``).

    Returns:
        ``k`` (at least 1), or None when nothing was checked.
    """
    if checked <= 0:
        return None
    share = min(max(wrong, 0), checked) / checked
    if wrong <= 0:
        upper = min(1.0, 3 / checked)
    else:
        z2 = WILSON_Z**2
        spread = WILSON_Z * math.sqrt(share * (1 - share) / checked + z2 / (4 * checked**2))
        upper = min(1.0, (share + z2 / (2 * checked) + spread) / (1 + z2 / checked))
    return max(1, math.floor(1 / upper + 1e-9))
