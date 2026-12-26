"""The "Most useful first" order of the images nobody labelled (active learning, NumPy only).

A person labels faster when each label teaches the model more. This module orders the images still to label
(or to review) so that the first ones are the most useful, from the cached L2-normalised embeddings and, once
a model exists, the margin and level of its suggestions:

- **Cold start** (no model yet): farthest-first traversal (k-center greedy). The first image is the one
  nearest to the mean of all the images (a typical one), and each next one is the image farthest (in cosine)
  from the labelled examples and from every image picked before, so the first labels cover the look of the
  dataset.
- **With a model**: uncertainty mixed with diversity. The images are ranked by their suggestion: Don't know
  first (they look new), then by margin ascending (the model hesitates between two classes). The order is
  built in blocks of ``BLOCK`` images: each block is picked, farthest-first, among the next ``POOL`` images of
  that ranking, so one block never spends its labels on near-copies or on one confusable pair; an image whose
  near-duplicate group already has an image in the block waits for a later block. After ``SPREAD_LIMIT``
  images the rest follows the ranking alone.
- **Drawn at random** (classification, ``draws``): the last ``AT_RANDOM`` images of each block are not
  picked by usefulness but drawn at random, in the order of a hash of their id (``draws_of``), so the order
  is the same every time. Labelling only the hard images biases the examples the threshold of Likely is
  calibrated on (``heads.margin_calibration``) until no answer is Likely any more; the images drawn at
  random keep a sample of every kind of image among the labels, so a person who follows the order still
  sees Likely answers. They carry the reason ``variety``.

**Strategy by round.** The first ``EXPLORE_ROUNDS`` rounds (a round is one learning) *explore*: blocks are
picked from the wide ``POOL`` so the labels cover the look of the dataset.
From the third round the classes are
covered and the labels go where the model hesitates: it *refines*, with a pool as small as the block, so a
block is the next ``BLOCK`` images of the uncertainty ranking and only their order inside it follows spread.

Each image gets a reason in words, never a number: ``unsure`` (a low margin), ``looks_new`` (Don't know) or
``variety`` (picked for coverage, or drawn at random); a Likely image after the spread part has none.

The constants were chosen by an offline replay on real images against a random order
(``tools/eval/classification/order.py``,
the measured table is in ``docs/models/classification.md``).

Images kept to measure are never passed here: the caller leaves them out, so the order of every other image
does not depend on them (the blind rule).
"""

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from continuous_learning.labeling.classes.review import DONT_KNOW, LIKELY

BLOCK = 10  # images picked together for spread (the size of a round of labels)
POOL = 30  # candidates a block is picked from, in the uncertainty ranking
SPREAD_LIMIT = 500  # images ordered with spread; the rest follows the ranking alone
CHUNK = 1024  # rows of a similarity matrix computed at a time
AT_RANDOM = 2  # images of each block drawn at random when the caller gives ``draws`` (see docs)
DRAW_PREFIX = "most-useful-order:"  # hashed with the id, so the draw is independent of any other hash of it
DRAW_BYTES = 6  # 48 bits: exact in a float64, so every draw is below 1

EXPLORE_ROUNDS = 2  # rounds that explore; from the next one the order refines
EXPLORE = "explore"
REFINE = "refine"

UNSURE = "unsure"
LOOKS_NEW = "looks_new"
VARIETY = "variety"
REASONS = (UNSURE, LOOKS_NEW, VARIETY)


@dataclass(frozen=True)
class Order:
    """The most useful order of some images.

    Attributes:
        rows: the candidate rows, most useful first (each row once).
        reasons: the reason of each row of ``rows`` (``unsure``, ``looks_new``, ``variety`` or None).
    """

    rows: np.ndarray
    reasons: list[str | None]


def strategy_of(round_number: int) -> str:
    """Name the strategy of the order a round suggests.

    Args:
        round_number: the round, 1 for the first learning of a type.

    Returns:
        ``explore`` for the first ``EXPLORE_ROUNDS`` rounds, ``refine`` from the next one.
    """
    return EXPLORE if round_number <= EXPLORE_ROUNDS else REFINE


def pool_of(round_number: int) -> int:
    """Give the number of candidates a block is picked from in a round.

    Args:
        round_number: the round, 1 for the first learning of a type.

    Returns:
        ``POOL`` while exploring, ``BLOCK`` (the next images of the ranking) while refining.
    """
    return POOL if strategy_of(round_number) == EXPLORE else BLOCK


def draws_of(ids: Sequence[str]) -> np.ndarray:
    """Give each image a fixed random number, the order in which it is drawn at random.

    Args:
        ids: the image ids.

    Returns:
        ``(n,)`` numbers in [0, 1) from a SHA-256 of the id, so the same image always gets the same number
        whatever the order or the number of the images.
    """
    found = [
        int.from_bytes(hashlib.sha256(f"{DRAW_PREFIX}{image_id}".encode()).digest()[:DRAW_BYTES], "big")
        for image_id in ids
    ]
    return np.array(found, dtype=np.float64) / 2.0 ** (8 * DRAW_BYTES)


def nearest_distance(vectors: np.ndarray, centres: np.ndarray, chunk: int = CHUNK) -> np.ndarray:
    """Give the cosine distance of each vector to its nearest centre.

    Args:
        vectors: float32 ``(n, dim)`` L2-normalised rows.
        centres: float32 ``(m, dim)`` L2-normalised rows.
        chunk: rows compared at a time.

    Returns:
        ``(n,)`` float64 distances (2.0, the largest, for every vector when there is no centre).
    """
    if not len(centres):
        return np.full(len(vectors), 2.0)
    found = np.empty(len(vectors))
    for start in range(0, len(vectors), chunk):
        found[start : start + chunk] = 1.0 - np.max(vectors[start : start + chunk] @ centres.T, axis=1)
    return found


def spread_order(vectors: np.ndarray, support: np.ndarray, limit: int = SPREAD_LIMIT) -> np.ndarray:
    """Order images by farthest-first traversal (k-center greedy), the cold start.

    Args:
        vectors: float32 ``(n, dim)`` L2-normalised embeddings of the images to order.
        support: float32 ``(m, dim)`` of the labelled images (may be empty).
        limit: images picked one by one; the rest follow by distance to the picked ones, farthest first.

    Returns:
        Every row once.
    """
    count = len(vectors)
    if not count:
        return np.zeros(0, dtype=int)
    data = np.asarray(vectors, dtype=np.float32)
    distance = nearest_distance(data, np.asarray(support, dtype=np.float32))
    taken = np.zeros(count, dtype=bool)
    picked: list[int] = []
    if not len(support):
        mean = data.mean(axis=0)
        first = int(np.argmax(data @ mean))
        picked.append(first)
        taken[first] = True
        distance = np.minimum(distance, 1.0 - data @ data[first])
    while len(picked) < min(limit, count):
        row = int(np.argmax(np.where(taken, -np.inf, distance)))
        picked.append(row)
        taken[row] = True
        distance = np.minimum(distance, 1.0 - data @ data[row])
    rest = np.flatnonzero(~taken)
    rest = rest[np.argsort(-distance[rest], kind="stable")]
    return np.concatenate([np.array(picked, dtype=int), rest])


def uncertainty_ranking(margins: np.ndarray, levels: Sequence[str]) -> np.ndarray:
    """Rank images by how much a label would teach: Don't know first, then by margin ascending.

    Args:
        margins: the margin of each suggestion (best score minus second best).
        levels: the level of each suggestion.

    Returns:
        Every row once (ties keep the input order).
    """
    unknown = np.array([level == DONT_KNOW for level in levels], dtype=bool)
    return np.lexsort((np.arange(len(margins)), np.asarray(margins, dtype=np.float64), ~unknown))


def reason_of(level: str) -> str | None:
    """Give the reason shown for an image ordered by its suggestion.

    Args:
        level: the level of its suggestion.

    Returns:
        ``looks_new`` for Don't know, ``unsure`` for Uncertain, None for Likely.
    """
    if level == DONT_KNOW:
        return LOOKS_NEW
    return None if level == LIKELY else UNSURE


def next_drawn(drawn: np.ndarray, taken: np.ndarray, cursor: int) -> int:
    """Find the next image drawn at random that is not taken yet.

    Args:
        drawn: the rows in the order they are drawn (``draws`` ascending).
        taken: which rows are already in the order.
        cursor: the first position of ``drawn`` that may not be taken yet.

    Returns:
        The position in ``drawn`` of that image, ``len(drawn)`` when every one is taken.
    """
    while cursor < len(drawn) and taken[drawn[cursor]]:
        cursor += 1
    return cursor


def most_useful_order(
    vectors: np.ndarray,
    support: np.ndarray,
    margins: np.ndarray | None = None,
    levels: Sequence[str] | None = None,
    groups: Sequence[str] | None = None,
    *,
    block: int = BLOCK,
    pool: int = POOL,
    limit: int = SPREAD_LIMIT,
    draws: np.ndarray | None = None,
) -> Order:
    """Order the images nobody labelled, most useful first.

    Args:
        vectors: float32 ``(n, dim)`` L2-normalised embeddings of the images to order.
        support: float32 ``(m, dim)`` of the labelled images (may be empty).
        margins: the margin of the suggestion of each image, or None when there is no model (cold start).
        levels: the level of each suggestion (needed with ``margins``).
        groups: the near-duplicate group of each image, or None (every image its own group).
        block: images picked together for spread.
        pool: candidates each block is picked from.
        limit: images ordered with spread; the rest follows the ranking alone.
        draws: the fixed random number of each image (``draws_of``), or None: with it, the last
            ``AT_RANDOM`` images of each block (at most ``block - 1``) are the next ones in its order.

    Returns:
        The order and the reason of each image.

    Raises:
        ValueError: if the lengths differ or ``levels`` is missing.
    """
    count = len(vectors)
    if groups is not None and len(groups) != count:
        raise ValueError("one group per image")
    if draws is not None and len(draws) != count:
        raise ValueError("one draw per image")
    if margins is None:
        rows = spread_order(vectors, support, limit)
        return Order(rows, [VARIETY] * len(rows))
    if levels is None or len(levels) != count or len(margins) != count:
        raise ValueError("one margin and one level per image")
    ranking = uncertainty_ranking(margins, levels)
    data = np.asarray(vectors, dtype=np.float32)
    distance = nearest_distance(data, np.asarray(support, dtype=np.float32))
    names = list(groups) if groups is not None else [str(row) for row in range(count)]
    drawn = np.argsort(draws, kind="stable") if draws is not None else np.zeros(0, dtype=int)
    at_random = min(AT_RANDOM, block - 1) if draws is not None else 0
    taken = np.zeros(count, dtype=bool)
    picked: list[int] = []
    random_rows: set[int] = set()
    cursor = 0  # the first position of ``ranking`` that may not be taken yet
    draw_cursor = 0  # the same in ``drawn``
    while len(picked) < min(limit, count):
        while taken[ranking[cursor]]:
            cursor += 1
        window = [int(row) for row in ranking[cursor:] if not taken[row]][:pool]
        in_block: set[str] = set()
        chosen = 0
        while chosen < block - at_random and len(picked) < min(limit, count):
            free = [row for row in window if not taken[row] and names[row] not in in_block]
            if not free:
                free = [row for row in window if not taken[row]]
                if not free:
                    break
            row = max(free, key=lambda item: distance[item])  # a tie keeps the ranking
            picked.append(row)
            taken[row] = True
            in_block.add(names[row])
            distance = np.minimum(distance, 1.0 - data @ data[row])
            chosen += 1
        for _ in range(at_random):
            draw_cursor = next_drawn(drawn, taken, draw_cursor)
            if draw_cursor == count or len(picked) >= min(limit, count):
                break
            row = int(drawn[draw_cursor])
            picked.append(row)
            taken[row] = True
            random_rows.add(row)
            distance = np.minimum(distance, 1.0 - data @ data[row])
    rest = [int(row) for row in ranking if not taken[row]]
    reasons: list[str | None] = [
        reason_of(levels[row]) if levels[row] != LIKELY and row not in random_rows else VARIETY
        for row in picked
    ] + [reason_of(levels[row]) for row in rest]
    return Order(np.array(picked + rest, dtype=int), reasons)
