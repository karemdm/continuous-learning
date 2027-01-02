"""What a person reads about the suggested boxes of a scope before reviewing them: counts, steps and a sample.

The functions work on the pool of a scope: ``[(image_id, suggestions)]`` with the suggestions of kind ``box``
of every image pending review (``Labels.pending_box_suggestions``), or the suggestions of kind ``mask`` and
``region`` of the segmentation type (``Labels.pending_mask_suggestions``): both carry ``class``, ``bbox``,
``score`` and ``level``, so the same counts, steps and sample serve them. The suggested class of a whole
image (``Labels.pending_class_suggestions``) has no ``bbox``: it covers the image. Nothing here is a label
and nothing is written.

- ``summarize`` counts boxes and images per level and gives the ``thresholds`` of the slider of the Label
  screen: score cutoffs placed by *rank* of the scores of the scope, so every step of the slider adds a
  similar number of boxes, each rounded *down* to the hundredth the screen writes, so the box a step stands on
  is shown at that step (a box is shown from a cutoff at or below its score). The first step is 0 (every
  suggestion).
- ``sample`` draws a seeded simple random sample of the boxes of one level, in random order, so every box of
  the batch has the same chance to be checked whatever its class, and the first boxes checked are a random
  sample too. A class that makes up most of the batch makes up most of the sample.
- ``level_runs`` names the runs the suggestions of one level come from, so a batch accept can tell that a
  newer version replaced them after the sample was drawn.
- ``error_bound`` turns what the person found in the sample into the ``k`` of "up to about 1 in k may still be
  wrong": the exact one-sided 95% upper bound (Clopper-Pearson) of the share of wrong boxes, valid for the
  whole batch because the sample is a simple random one. It is a bound, never "safe".
- ``unchecked_bound`` does the same for a batch of known size: the checked suggestions are not at risk (a
  wrong one leaves its image out, a right one is written as checked), so it bounds how many of the
  suggestions left unchecked may be wrong, with the exact bound of a draw without replacement
  (hypergeometric). When the sample holds the whole batch, nothing is accepted unchecked.
"""

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass

from continuous_learning.core.storage import JsonObject
from continuous_learning.labeling.boxes.review import PROMPT
from continuous_learning.labeling.classes.review import LIKELY, UNCERTAIN

LEVELS: tuple[str, ...] = (LIKELY, UNCERTAIN)
STEPS = 20  # the slider has this many positions above "everything"
SAMPLE_DEFAULT = 30  # a sample of 30 boxes bounds the error at about 1 in 10 when all are right
SAMPLE_MAX = 300
BOUND_RISK = 0.05  # the one-sided 95% upper bound of the share of wrong boxes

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
        from_text: the boxes found from a text (with a ``prompt``), which no version made.
    """

    boxes: dict[str, int]
    images: dict[str, int]
    thresholds: tuple[float, ...]
    from_text: int = 0


def rank_steps(scores: Sequence[float], steps: int = STEPS) -> tuple[float, ...]:
    """Place the cutoffs of the slider by rank of the scores, so each step hides a similar number of boxes.

    Args:
        scores: the score of every suggested box of the scope.
        steps: the number of cutoffs above 0.

    Returns:
        ``(0.0, ...)`` ascending and without repeats, each a hundredth at or below the score of a box
        (``step_below``); just ``(0.0,)`` when there are no scores.
    """
    ordered = sorted(scores)
    cuts = {0.0}
    for number in range(1, steps + 1):
        if ordered:
            cuts.add(step_below(float(ordered[min(len(ordered) - 1, number * len(ordered) // (steps + 1))])))
    return tuple(sorted(cuts))


def step_below(score: float) -> float:
    """Give the step of the slider of a box: its score rounded down to the hundredth the screen writes.

    A box is shown from the cutoffs at or below its score, so the box a step is placed on stays in view at
    that step, and the number written beside the slider (two decimals) is the very cutoff applied and sent.

    Args:
        score: the score of the box, from 0 to 1.

    Returns:
        The highest hundredth not above the score.
    """
    hundredths = round(score * 100)  # 0.29 * 100 is 28.999…: a score that is a hundredth keeps it
    if hundredths / 100 > score:
        hundredths -= 1
    return max(hundredths, 0) / 100


def summarize(pool: Pool) -> BoxSummary:
    """Count the suggested boxes of a scope per level and place the steps of the slider.

    Args:
        pool: the suggested boxes of each image pending review.

    Returns:
        The counts, the thresholds and how many boxes were found from a text.
    """
    boxes = dict.fromkeys(LEVELS, 0)
    images = dict.fromkeys(LEVELS, 0)
    scores: list[float] = []
    from_text = 0
    for _, suggestions in pool:
        seen: set[str] = set()
        for item in suggestions:
            level = str(item.get("level"))
            if level in boxes:
                boxes[level] += 1
                seen.add(level)
            scores.append(float(item.get("score") or 0.0))
            from_text += PROMPT in item
        for level in seen:
            images[level] += 1
    return BoxSummary(boxes, images, rank_steps(scores), from_text)


def sample(pool: Pool, level: str, count: int, seed: int) -> list[JsonObject]:
    """Draw a seeded simple random sample of the suggested boxes of one level, in random order.

    Every box of the level has the same chance to be drawn, so the share of wrong boxes in the sample (or in
    its first boxes) estimates the share in the whole batch, whatever the mix of classes. The same pool,
    level, count and seed give the same sample, so a person can come back to it.

    Args:
        pool: the suggested boxes of each image pending review.
        level: ``likely`` or ``uncertain``.
        count: how many boxes at most.
        seed: the seed of the draw.

    Returns:
        ``[{image_id, id, kind, class_id, bbox, level, run}]``, at most ``count`` (fewer when the scope has
        fewer); ``run`` is the run that made the suggestion, or None when it was not recorded.
    """
    items: list[JsonObject] = [
        {
            "image_id": image_id,
            "id": str(item["id"]),
            "kind": str(item.get("kind", "box")),
            "class_id": str(item["class"]),
            "bbox": [float(value) for value in item.get("bbox", WHOLE_IMAGE)],
            "level": level,
            "run": str(item["run"]) if item.get("run") else None,
        }
        for image_id, suggestions in pool
        for item in suggestions
        if item.get("level") == level
    ]
    return random.Random(seed).sample(items, min(max(count, 0), len(items)))


def level_runs(pool: Pool, level: str) -> list[str]:
    """Name the runs that made the suggestions of one level of a scope.

    Args:
        pool: the suggested boxes of each image pending review.
        level: ``likely`` or ``uncertain``.

    Returns:
        The runs, sorted, each once; a suggestion without a recorded run adds none.
    """
    return sorted(
        {
            str(item["run"])
            for _, suggestions in pool
            for item in suggestions
            if item.get("level") == level and item.get("run")
        }
    )


def _at_most(wrong: int, checked: int, share: float) -> float:
    """Give the chance of at most ``wrong`` wrong boxes in ``checked`` when a share ``share`` is wrong.

    Args:
        wrong: the number of wrong boxes, at least 0.
        checked: the number of boxes checked, above ``wrong``.
        share: the share of wrong boxes, strictly between 0 and 1.

    Returns:
        The binomial probability ``P(X <= wrong)``.
    """
    log_right, log_wrong = math.log1p(-share), math.log(share)
    total = 0.0
    for found in range(wrong + 1):
        log_ways = math.lgamma(checked + 1) - math.lgamma(found + 1) - math.lgamma(checked - found + 1)
        total += math.exp(log_ways + found * log_wrong + (checked - found) * log_right)
    return total


def _hyper_at_most(wrong: int, checked: int, bad: int, total: int) -> float:
    """Give the chance of at most ``wrong`` wrong ones in ``checked`` drawn from a batch with ``bad`` wrong.

    Args:
        wrong: the number of wrong ones found, at least 0.
        checked: the number drawn, without replacement.
        bad: the number of wrong ones in the batch.
        total: the size of the batch, at least ``checked`` and ``bad``.

    Returns:
        The hypergeometric probability ``P(X <= wrong)``.
    """
    log_all = math.lgamma(total + 1) - math.lgamma(checked + 1) - math.lgamma(total - checked + 1)
    chance = 0.0
    for found in range(max(0, checked - (total - bad)), min(wrong, bad, checked) + 1):
        log_ways = (
            math.lgamma(bad + 1)
            - math.lgamma(found + 1)
            - math.lgamma(bad - found + 1)
            + math.lgamma(total - bad + 1)
            - math.lgamma(checked - found + 1)
            - math.lgamma(total - bad - checked + found + 1)
        )
        chance += math.exp(log_ways - log_all)
    return chance


def unchecked_bound(total: int, checked: int, wrong: int) -> tuple[int, int]:
    """Say how many of the suggestions of a batch left unchecked may still be wrong after a random sample.

    The sample is a simple random one drawn without replacement from the ``total`` suggestions of the batch,
    so the exact one-sided 95% upper bound of the wrong ones in the batch is the largest number under which
    finding at most ``wrong`` wrong ones in ``checked`` still has a chance of 5% or more (hypergeometric). The
    checked ones are not at risk, so the bound of the unchecked rest is that number less ``wrong``; it is
    never below 1 while some are unchecked, so the claim is never "none".

    Args:
        total: how many suggestions the batch has.
        checked: how many of them the person checked.
        wrong: how many of those were wrong (at most ``checked``).

    Returns:
        ``(unchecked, most)``: the suggestions left unchecked and how many of them may still be wrong;
        ``(0, 0)`` when the sample holds the whole batch.
    """
    checked = max(checked, 0)
    wrong = min(max(wrong, 0), checked)
    unchecked = max(total - checked, 0)
    if unchecked == 0:
        return 0, 0
    total = checked + unchecked
    low, high = wrong, wrong + unchecked  # P(X <= wrong) falls as the wrong ones of the batch grow
    while low < high:
        middle = (low + high + 1) // 2
        if _hyper_at_most(wrong, checked, middle, total) >= BOUND_RISK:
            low = middle
        else:
            high = middle - 1
    return unchecked, max(1, low - wrong)


def error_bound(checked: int, wrong: int) -> int | None:
    """Say how rare the wrong boxes of a batch still are after a person checked a random sample of it.

    The bound is the exact one-sided 95% upper bound (Clopper-Pearson) of the share of wrong boxes: the
    largest share under which finding at most ``wrong`` wrong boxes in ``checked`` still has a chance of 5%
    or more. With no wrong box it is ``1 - 0.05 ** (1 / checked)``, about the rule of three (``3 / checked``).
    The sample is a simple random one of the batch (``sample``), so the bound holds for the whole batch. The
    answer is the ``k`` of "up to about 1 in k may still be wrong", rounded down to a whole number, so the
    claim never promises a rarer error than the bound allows.

    Args:
        checked: how many boxes the person checked.
        wrong: how many of them were wrong (at most ``checked``).

    Returns:
        ``k`` (at least 1), or None when nothing was checked.
    """
    if checked <= 0:
        return None
    wrong = min(max(wrong, 0), checked)
    if wrong == checked:
        return 1
    low, high = wrong / checked, 1.0
    for _ in range(100):  # bisection: the chance falls as the share grows
        middle = (low + high) / 2
        if middle > 0 and _at_most(wrong, checked, middle) > BOUND_RISK:
            low = middle
        else:
            high = middle
    return max(1, math.floor(1 / high))
