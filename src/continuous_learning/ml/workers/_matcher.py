"""Matcher in NumPy: SAM prompted at patches matched both ways with a few examples, masks scored by an EMD.

The method of Liu et al., "Matcher: Segment Anything with One Shot Using All-Purpose Feature Matching" (ICLR
2024), ported from ``matcher/Matcher.py`` of https://github.com/aim-uofa/Matcher at commit
``d59b6c761f427d52b1ba00132a6b3488f169d039``. For one class and one query image:

1. **Matching.** The patch tokens of the shots (all shots together) and of the query are compared (cosine).
   The patches inside the masks of the shots are assigned one to one to query patches (Hungarian, maximising
   the similarity); the matched query patches are assigned back to all the patches of the shots, and a match
   stays when it comes back inside a mask. Of more than 40 matches the better half stays.
2. **Prompts.** The matched patches are grouped by k-means++ into ``CENTRES`` centres, and every set of 4 to 6
   centres (all of them, or 30 random sets of each size beyond 8 centres) is one prompt of positive points;
   SAM decodes one mask per prompt.
3. **Scores.** A mask scores ``alpha * (1 - EMD) + beta * purity * coverage ** exp``: the earth mover's
   distance between the patches inside the masks of the shots and the patches under the mask (cost
   ``(1 - cosine) / 2``, uniform weights), the share of matched points per patch of the mask and the share of
   matched points it covers.
4. **Merge.** The ``merge`` best masks whose score is above ``merge_threshold`` times the best are joined.

Differences, all small: the EMD is the entropic (Sinkhorn) approximation on at most ``EMD_POINTS`` patches of
each side (seeded), not an exact solver; the Hungarian assignment uses scipy when it is installed and an exact
NumPy version otherwise; the masks are kept on the working grid of ``_gfsam`` and a point prompt is at the
centre of its patch. The defaults are those of ``main_oss.py`` (``alpha`` 1, ``beta`` 0, ``exp`` 0, 8 centres,
sets of 4 to 6, 30 sets, 10 merged, threshold 0.7). The ``instance`` output of the repository is not used: the
family gives the class of each pixel.

The 2-Clause BSD License, Copyright (c) 2023 Advanced Intelligent Machines (AIM).

Redistribution and use in source and binary forms, with or without modification, are permitted provided that
the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this list of conditions and the
   following disclaimer.
2. Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the
   following disclaimer in the documentation and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED
WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A
PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY
DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR
OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH
DAMAGE.

The README of the repository adds: for academic use; commercial use needs the permission of the authors. The
family is marked research only.
"""

import importlib
import itertools
from dataclasses import dataclass

import _gfsam
import numpy as np

CENTRES = 8  # k-means++ centres of the matched points
SAMPLE_RANGE = (4, 6)  # the sizes of the sets of centres that become prompts
SAMPLE_ITERATIONS = 30  # random sets of each size beyond ``CENTRES`` points
KMEANS_ITERATIONS = 100
KMEANS_RETRIES = 10
REDUCE_FROM = 40  # beyond this many matches only the better half stays
EMD_POINTS = 256  # the most patches of each side of the EMD
SINKHORN_REG = 0.05
SINKHORN_ITERATIONS = 100
INF = 1e9


@dataclass(frozen=True)
class Settings:
    """The parameters of the merge and the score of the masks.

    Attributes:
        merge: how many of the best masks can be joined (``num_merging_mask``).
        merge_threshold: a mask joins when its score is above this share of the best
            (``topk_scores_threshold``).
        alpha: the weight of the EMD score.
        beta: the weight of purity times coverage.
        exp: the power of coverage.
    """

    merge: int = 10
    merge_threshold: float = 0.7
    alpha: float = 1.0
    beta: float = 0.0
    exp: float = 0.0


def hungarian(cost: np.ndarray) -> np.ndarray:
    """Solve the assignment of each row to a distinct column at the least total cost (rows at most columns).

    The shortest augmenting path method, exact, in O(rows ** 2 * columns).

    Args:
        cost: float ``(n, m)`` with ``n <= m``.

    Returns:
        int ``(n,)``: the column of each row.
    """
    rows, cols = cost.shape
    u, v = np.zeros(rows + 1), np.zeros(cols + 1)
    owner = np.zeros(cols + 1, dtype=np.int64)  # the row (1-based) holding each column, 0 for none
    way = np.zeros(cols + 1, dtype=np.int64)
    for row in range(1, rows + 1):
        owner[0], col = row, 0
        least = np.full(cols + 1, np.inf)
        used = np.zeros(cols + 1, dtype=bool)
        while owner[col] != 0:
            used[col] = True
            current = owner[col]
            reduced = cost[current - 1] - u[current] - v[1:]
            free = ~used[1:]
            better = free & (reduced < least[1:])
            least[1:][better] = reduced[better]
            way[1:][better] = col
            masked = np.where(free, least[1:], np.inf)
            nxt = int(np.argmin(masked)) + 1
            delta = masked[nxt - 1]
            u[owner[used]] += delta
            v[used] -= delta
            least[1:][free] -= delta
            col = nxt
        while col:
            back = way[col]
            owner[col] = owner[back]
            col = back
    assigned = np.zeros(rows, dtype=np.int64)
    for col in range(1, cols + 1):
        if owner[col]:
            assigned[owner[col] - 1] = col - 1
    return assigned


def assign(scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Assign rows to distinct columns at the greatest total score (``linear_sum_assignment``, maximising).

    Args:
        scores: float ``(n, m)``.

    Returns:
        The rows and their columns, rows in increasing order (``min(n, m)`` pairs).
    """
    try:
        optimize = importlib.import_module("scipy.optimize")
    except ImportError:
        optimize = None
    if optimize is not None:
        rows, cols = optimize.linear_sum_assignment(scores, maximize=True)
        return np.asarray(rows, dtype=np.int64), np.asarray(cols, dtype=np.int64)
    if scores.shape[0] <= scores.shape[1]:
        return np.arange(scores.shape[0]), hungarian(-scores)
    cols = hungarian(-scores.T)
    order = np.argsort(cols)
    return cols[order], np.arange(scores.shape[1])[order]


def sinkhorn_emd(cost: np.ndarray) -> float:
    """Approximate the earth mover's distance between two sets with uniform weights (entropic, Sinkhorn).

    Args:
        cost: float ``(n, m)`` from 0 to 1.

    Returns:
        The cost of the transport plan.
    """
    kernel = np.exp(-cost.astype(np.float64) / SINKHORN_REG)
    a = np.full(cost.shape[0], 1.0 / cost.shape[0])
    b = np.full(cost.shape[1], 1.0 / cost.shape[1])
    v = np.ones(cost.shape[1])
    for _ in range(SINKHORN_ITERATIONS):
        u = a / np.maximum(kernel @ v, 1e-300)
        v = b / np.maximum(kernel.T @ u, 1e-300)
    plan = u[:, None] * kernel * v[None, :]
    return float((plan * cost).sum())


def kmeans_pp(points: np.ndarray, count: int, rng: np.random.Generator) -> np.ndarray:
    """Group points by k-means++ and give the centres, started again when a centre is left without points.

    Args:
        points: float ``(P, 2)``.
        count: how many centres (at most the points).
        rng: the seeded generator.

    Returns:
        float ``(count, 2)``.
    """
    centres = points[:count]
    for _ in range(KMEANS_RETRIES):
        centres = points[[int(rng.integers(len(points)))]]
        for _ in range(count - 1):
            nearest = np.linalg.norm(points[:, None] - centres[None], axis=2).min(axis=1) + 1e-6
            chosen = int(rng.choice(len(points), p=nearest**2 / (nearest**2).sum()))
            centres = np.concatenate([centres, points[[chosen]]])
        for _ in range(KMEANS_ITERATIONS):
            labels = np.argmin(np.linalg.norm(points[:, None] - centres[None], axis=2), axis=1)
            if len(np.unique(labels)) < count:
                break
            moved = np.stack([points[labels == number].mean(axis=0) for number in range(count)])
            if np.allclose(moved, centres):
                break
            centres = moved
        labels = np.argmin(np.linalg.norm(points[:, None] - centres[None], axis=2), axis=1)
        if len(np.unique(labels)) == count:
            break
    return centres


def matched_patches(similarity: np.ndarray, inside: np.ndarray) -> np.ndarray:
    """Match the patches inside the masks of the shots with query patches, both ways, and keep the better.

    Args:
        similarity: the cosine ``(N_shots, N)`` of every shot patch to every query patch.
        inside: bool ``(N_shots,)``, the shot patches inside a mask.

    Returns:
        int: the query patches matched (no repeats), best match first.
    """
    held = np.flatnonzero(inside)
    if not held.size:
        return np.zeros(0, dtype=np.int64)
    forward = similarity[held]
    rows, cols = assign(forward)
    scores = forward[rows, cols]
    _, back = assign(similarity.T[cols])
    kept = np.isin(back, held)
    if kept.any():
        cols, scores = cols[kept], scores[kept]
    keep = len(scores) // 2 if len(scores) > REDUCE_FROM else len(scores)
    best = cols[np.argsort(-scores, kind="stable")[:keep]]
    _, first = np.unique(best, return_index=True)
    result: np.ndarray = best[np.sort(first)]
    return result


def prompt_sets(centres: np.ndarray, rng: np.random.Generator) -> list[np.ndarray]:
    """Give the prompts: every set of 4 to 6 centres, or 30 random sets of each size beyond 8 centres.

    Args:
        centres: float ``(C, 2)``.
        rng: the seeded generator.

    Returns:
        One array ``(K, size, 2)`` per size.
    """
    sets = []
    low, high = min(SAMPLE_RANGE[0], len(centres)), min(SAMPLE_RANGE[1], len(centres))
    for size in range(low, high + 1):
        if len(centres) > CENTRES:
            index = np.stack(
                [rng.choice(len(centres), size, replace=False) for _ in range(SAMPLE_ITERATIONS)]
            )
        else:
            index = np.asarray(list(itertools.combinations(range(len(centres)), size)))
        sets.append(centres[index])
    return sets


def mask_score(
    cost: np.ndarray,
    mask: np.ndarray,
    points: np.ndarray,
    side: int,
    rng: np.random.Generator,
    settings: Settings,
) -> float:
    """Score one mask: the EMD to the patches of the shots, purity and coverage of the matched points.

    Args:
        cost: ``(1 - cosine) / 2`` of the shot patches inside a mask (rows) to every query patch ``(R, N)``.
        mask: bool ``(WORK, WORK)``.
        points: float ``(P, 2)`` relative ``(x, y)``, the matched points.
        side: the side of the patch grid.
        rng: the seeded generator.
        settings: the weights of the score.

    Returns:
        The score.
    """
    area = _gfsam.shares(mask, side).reshape(-1)
    cells = np.flatnonzero(area > (0.0 if area.max() > 0 else area.max() - 1e-6))
    rows = np.arange(cost.shape[0])
    if len(rows) > EMD_POINTS:
        rows = np.sort(rng.choice(len(rows), EMD_POINTS, replace=False))
    if len(cells) > EMD_POINTS:
        cells = np.sort(rng.choice(cells, EMD_POINTS, replace=False))
    emd = 1.0 - sinkhorn_emd(cost[np.ix_(rows, cells)])
    at = np.minimum((points * mask.shape[0]).astype(int), mask.shape[0] - 1)
    inside = int(mask[at[:, 1], at[:, 0]].sum())
    purity = inside / max(float((area > 0).sum()), 1.0) + 1e-6
    coverage = inside / len(points) + 1e-6
    score: float = settings.alpha * emd + settings.beta * purity * coverage**settings.exp
    return score


def merge(masks: np.ndarray, scores: np.ndarray, settings: Settings) -> tuple[np.ndarray, np.ndarray]:
    """Join the best masks whose score is high enough against the best.

    Args:
        masks: bool ``(K, WORK, WORK)``.
        scores: their scores ``(K,)``.
        settings: how many and from which share of the best.

    Returns:
        The region (bool) and the score of each of its pixels (the best score of a mask that covers it).
    """
    top = np.argsort(-scores, kind="stable")[: min(settings.merge, len(scores))]
    best = scores[top]
    if settings.merge_threshold > 0:
        best = best / best.max() if best.max() > 0 else best
    region = np.zeros(masks.shape[1:], dtype=bool)
    score = np.zeros(masks.shape[1:], dtype=np.float32)
    for row, share in zip(top, best, strict=True):
        if share > settings.merge_threshold:
            region |= masks[row]
            covered = np.where(masks[row], np.clip(scores[row], 0.0, 1.0), 0.0)
            score = np.maximum(score, covered).astype(np.float32)
    return region, score


def segment(
    query: np.ndarray,
    shots: list[np.ndarray],
    weights: list[np.ndarray],
    decode: _gfsam.Decode,
    rng: np.random.Generator,
    settings: Settings,
) -> _gfsam.Found:
    """Find the region of one class on a query image from its shots.

    Args:
        query: float ``(g, g, D)``, the patch tokens of the query.
        shots: per shot, float ``(g, g, D)``.
        weights: per shot, float ``(g, g)``, the share of each patch its mask covers.
        decode: SAM, from prompts of relative points to one mask each on the working grid.
        rng: the seeded generator (the centres and the sets of prompts).
        settings: the merge and the score.

    Returns:
        The region, the score of its pixels, the positive prior and the number of prompts.
    """
    side = query.shape[0]
    tokens = _gfsam.unit(query.reshape(-1, query.shape[2]))
    similarity = np.concatenate([_gfsam.unit(shot.reshape(-1, shot.shape[2])) @ tokens.T for shot in shots])
    inside = np.concatenate([weight.reshape(-1) > 0 for weight in weights])
    flat = [weight.reshape(-1).astype(np.float32) for weight in weights]
    count = len(flat[0])
    _, mean = _gfsam.prior([similarity[n * count : (n + 1) * count] for n in range(len(flat))], flat)
    prior = _gfsam.stretch(mean.reshape(side, side))
    empty = np.zeros((_gfsam.WORK, _gfsam.WORK), dtype=bool)
    matched = matched_patches(similarity, inside)
    if not matched.size:
        return _gfsam.Found(empty, np.zeros(empty.shape, np.float32), prior, 0)
    points = (np.stack([matched % side, matched // side], axis=1).astype(np.float32) + 0.5) / side
    centres = kmeans_pp(points, min(CENTRES, len(points)), rng)
    sets = prompt_sets(centres, rng)
    masks = np.concatenate([decode(prompts.astype(np.float32)) for prompts in sets])
    cost = (1.0 - similarity[inside]) / 2.0
    scores = np.asarray([mask_score(cost, mask, points, side, rng, settings) for mask in masks])
    region, score = merge(masks, scores, settings)
    return _gfsam.Found(region, score, prior, int(len(masks)))
