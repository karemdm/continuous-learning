"""GF-SAM in NumPy: the point prompts of SAM chosen by a graph over the DINOv2 matches of a few examples.

The method of Zhang et al., "Bridge the Points: Graph-based Few-shot Segment Anything Semantically" (NeurIPS
2024), ported from ``matcher/GFSAM.py`` of https://github.com/ANDYZAQ/GF-SAM at commit
``f227d1d856c6cd33b420b18411e28369365bec02`` (MIT licence, below). For one class and one query image:

1. **Priors.** The patch tokens of the query are compared (cosine) with those of each shot. Inside the mask of
   the shot, the most and the mean similarity of each query patch give the positive maps; outside it, the
   negative ones. Several shots are averaged.
2. **Points.** The product of the positive maps, scaled to 0 to 1, is cleared where the negative mean map is
   higher; its sum (at most ``max_points``) is how many of its best patches become positive point prompts.
3. **Masks.** SAM decodes one mask per point (a single mask, not three), all points in batches.
4. **Graph.** A mask that covers another point links the two; the weakly connected groups of points are the
   clusters.
5. **Mask growth.** In each cluster the masks, best first, join the region while the part they add is mostly
   on the positive side (``mean ** 2 > negative mean * half``).
6. **Consistency.** A point stays when its own cluster, judged by the self-similarity of the query divided by
   the distance to the cluster, is the closest; a cluster where most points disagree is dropped.
7. **Selection.** The union of the masks that are both grown and consistent is the region; when there is none,
   the one mask with the best cluster score is. The score of a pixel is the best mean of the positive mean map
   inside a chosen mask that covers it (``prob_masks`` upstream).

Differences, all small: the masks are kept on a square working grid of ``WORK`` cells (the image squashed)
instead of 1024 pixels, a mask on the patch grid is the share of each patch it covers (the bilinear resize
upstream) or the cell at the centre of the patch (nearest), and a point prompt is at the centre of its patch.

MIT License, Copyright (c) 2024 ANDYZAQ. Permission is hereby granted, free of charge, to any person obtaining
a copy of this software and associated documentation files (the "Software"), to deal in the Software without
restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute,
sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do
so, subject to the following conditions: The above copyright notice and this permission notice shall be
included in all copies or substantial portions of the Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT
WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE
LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from PIL import Image

WORK = 256  # the side of the square grid the masks are kept on
MAX_POINTS = 128  # the most point prompts of one class (the cap of the method, "for efficiency")
EPS = 1e-6
COSINE_EPS = 1e-7
POSITIVE = 1  # a point whose mask joins the region
WAITING = 2  # a point grown or consistent but not both: its mask is a fallback

# prompts of relative (x, y) points (K, P, 2) to the boolean masks (K, WORK, WORK) SAM decodes, one each
Decode = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class Found:
    """What the method found for one class on one image.

    Attributes:
        mask: bool ``(WORK, WORK)``, the region.
        score: float32 ``(WORK, WORK)``, the score of each pixel of the region (0 elsewhere).
        prior: float32 ``(WORK, WORK)``, the positive mean similarity map, stretched.
        points: how many point prompts were decoded.
    """

    mask: np.ndarray
    score: np.ndarray
    prior: np.ndarray
    points: int


def stretch(grid: np.ndarray, side: int = WORK) -> np.ndarray:
    """Stretch a map of the patch grid to the working grid (bilinear).

    Args:
        grid: float ``(g, g)``.
        side: the side of the result.

    Returns:
        float32 ``(side, side)``.
    """
    picture = Image.fromarray(grid.astype(np.float32), mode="F").resize(
        (side, side), Image.Resampling.BILINEAR
    )
    return np.asarray(picture, dtype=np.float32)


def shares(mask: np.ndarray, side: int) -> np.ndarray:
    """Give the share of each patch a mask covers.

    Args:
        mask: bool ``(H, W)``.
        side: the side of the patch grid.

    Returns:
        float32 ``(side, side)`` from 0 to 1.
    """
    picture = Image.fromarray(mask.astype(np.float32), mode="F").resize((side, side), Image.Resampling.BOX)
    return np.clip(np.asarray(picture, dtype=np.float32), 0.0, 1.0)


def centres(mask: np.ndarray, side: int) -> np.ndarray:
    """Give the cell of a mask at the centre of each patch (a nearest resize).

    Args:
        mask: bool ``(H, W)``.
        side: the side of the patch grid.

    Returns:
        bool ``(side, side)``.
    """
    rows = np.minimum(((np.arange(side) + 0.5) * mask.shape[0] / side).astype(int), mask.shape[0] - 1)
    cols = np.minimum(((np.arange(side) + 0.5) * mask.shape[1] / side).astype(int), mask.shape[1] - 1)
    picked: np.ndarray = mask[np.ix_(rows, cols)]
    return picked


def unit(tokens: np.ndarray) -> np.ndarray:
    """Scale each token to length 1.

    Args:
        tokens: ``(N, D)``.

    Returns:
        float32 ``(N, D)``.
    """
    norms = np.linalg.norm(tokens, axis=1, keepdims=True)
    result: np.ndarray = (tokens / (norms + COSINE_EPS)).astype(np.float32)
    return result


def prior(similarities: list[np.ndarray], weights: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Give the most and the mean similarity of each query patch to the weighted patches of each shot.

    Args:
        similarities: per shot, the cosine ``(N_shot, N)`` of its patches to those of the query.
        weights: per shot, the weight of each of its patches ``(N_shot,)`` (a mask share, or its complement).

    Returns:
        The most and the mean similarity ``(N,)``, each averaged over the shots.
    """
    most, mean = [], []
    for similarity, weight in zip(similarities, weights, strict=True):
        weighted = similarity * weight[:, None]
        mean.append(weighted.mean(axis=0) / (float(weight.sum()) / weight.shape[0] + COSINE_EPS))
        most.append(weighted.max(axis=0))
    return np.mean(most, axis=0).astype(np.float32), np.mean(mean, axis=0).astype(np.float32)


def scaled(values: np.ndarray) -> np.ndarray:
    """Scale a map to 0 to 1 by its least and greatest value.

    Args:
        values: any map.

    Returns:
        float32 of the same shape.
    """
    low = float(values.min())
    result: np.ndarray = ((values - low) / (float(values.max()) - low + EPS)).astype(np.float32)
    return result


def find_points(selected: np.ndarray, max_points: int) -> np.ndarray:
    """Pick the patches that become point prompts: as many of the best as the map sums to.

    Args:
        selected: float ``(g, g)``, the cleared product of the positive maps.
        max_points: the most points.

    Returns:
        int ``(P, 2)`` patches as ``(x, y)``, ordered by column then row (as upstream).
    """
    total = float(selected.sum())
    count = min(int(total), max_points)
    if count == 0 and total > 0:
        count = 1
    hot = np.zeros(selected.size, dtype=bool)
    hot[np.argsort(-selected.reshape(-1), kind="stable")[:count]] = True
    found: np.ndarray = np.argwhere(hot.reshape(selected.shape).T)
    return found


def weak_components(adjacent: np.ndarray) -> np.ndarray:
    """Label the weakly connected components of a directed graph.

    Args:
        adjacent: bool ``(K, K)``, an edge from row to column.

    Returns:
        int ``(K,)``, components numbered from 0 in the order their first node appears.
    """
    count = adjacent.shape[0]
    parent = np.arange(count)
    for row, col in np.argwhere(adjacent | adjacent.T):
        first, second = _root(parent, int(row)), _root(parent, int(col))
        if first != second:
            parent[max(first, second)] = min(first, second)
    roots = np.asarray([_root(parent, node) for node in range(count)])
    _, labels = np.unique(roots, return_inverse=True)
    result: np.ndarray = labels.astype(np.int64)
    return result


def _root(parent: np.ndarray, node: int) -> int:
    """Follow a node to the root of its set, shortening the path.

    Args:
        parent: the parent of each node (changed in place).
        node: the node.

    Returns:
        The root.
    """
    while parent[node] != node:
        parent[node] = parent[parent[node]]
        node = int(parent[node])
    return node


def grow(
    grids: np.ndarray, labels: np.ndarray, mean_sq: np.ndarray, negative: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Grow the region of each cluster with its masks, best first, while they add mostly positive patches.

    Args:
        grids: float ``(K, g, g)``, the share of each patch each mask covers.
        labels: the cluster of each mask ``(K,)``.
        mean_sq: the positive mean map squared ``(g, g)``.
        negative: the negative mean map times the middle of the positive mean map ``(g, g)``.

    Returns:
        Whether each mask joined (``(K,)`` int, 0 or 1) and the score of its cluster ``(K,)``.
    """
    joined = np.zeros(labels.shape[0], dtype=np.int64)
    scores = np.zeros(labels.shape[0], dtype=np.float32)
    positive = (mean_sq > negative).astype(np.float32)
    gain = mean_sq - negative
    for cluster in range(int(labels.max()) + 1 if labels.size else 0):
        members = np.flatnonzero(labels == cluster)
        quality = (grids[members] * gain).sum(axis=(1, 2)) / (grids[members].sum(axis=(1, 2)) + EPS)
        inner = np.zeros(gain.shape, dtype=np.float32)
        pos = neg = 0.0
        for at in np.argsort(-quality, kind="stable"):
            part = grids[members[at]] * (1.0 - inner)
            pos, neg = float((positive * part).sum()), float(((1.0 - positive) * part).sum())
            if pos > neg:
                inner += part
                joined[members[at]] = 1
        scores[members] = pos - neg  # the last mask of the cluster, as upstream
    return joined, scores


def consistent(
    self_similarity: np.ndarray, grids: np.ndarray, labels: np.ndarray, joined: np.ndarray, points: np.ndarray
) -> np.ndarray:
    """Mark each point by how far its cluster agrees with it: positive, waiting or dropped.

    Args:
        self_similarity: the cosine of the query patches to themselves ``(N, N)``.
        grids: float ``(K, g, g)``, the share of each patch each mask covers.
        labels: the cluster of each point ``(K,)``.
        joined: whether its mask joined the region ``(K,)``.
        points: int ``(K, 2)`` patches as ``(x, y)``.

    Returns:
        int ``(K,)``: ``POSITIVE``, ``WAITING`` or 0.
    """
    side = grids.shape[1]
    clusters = int(labels.max()) + 1
    unions = np.stack([shares(grids[labels == cluster].max(axis=0) > 0, side) for cluster in range(clusters)])
    flat = unions.reshape(clusters, -1)
    maps = (flat @ self_similarity) / (flat.sum(axis=1, keepdims=True) + COSINE_EPS)  # the mean map of each
    near = maps[:, points[:, 1] * side + points[:, 0]]  # (clusters, K)
    distance = np.linalg.norm(points[:, None, :].astype(np.float32) - points[None, :, :], axis=2)
    nearest = np.stack([distance[:, labels == cluster].min(axis=1) for cluster in range(clusters)])
    nearest[nearest == 0] = 1.0
    agree = (np.argmax(near / nearest, axis=0) == labels).astype(np.int64)
    for cluster in range(clusters):
        members = labels == cluster
        if int(agree[members].sum()) < int(members.sum()) - int(agree[members].sum()):
            agree[members] = 0
    marks = ((agree + joined) > 0).astype(np.int64) * WAITING
    marks[(agree * joined) > 0] = POSITIVE
    result: np.ndarray = marks
    return result


def choose(
    masks: np.ndarray, marks: np.ndarray, scores: np.ndarray, mean_map: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Join the positive masks; with none, keep the waiting mask of the best cluster.

    Args:
        masks: bool ``(K, WORK, WORK)``.
        marks: the mark of each point (``consistent``).
        scores: the score of the cluster of each mask (``grow``).
        mean_map: the positive mean map, stretched ``(WORK, WORK)``.

    Returns:
        The region (bool) and the score of each of its pixels (float32), both ``(WORK, WORK)``.
    """
    picked: np.ndarray = np.flatnonzero(marks == POSITIVE)
    if not picked.size:
        fallback = np.where(marks == WAITING, scores, 0.0)
        picked = np.asarray([int(np.argmax(fallback))], dtype=np.int64)
    region = np.zeros(masks.shape[1:], dtype=bool)
    score = np.zeros(masks.shape[1:], dtype=np.float32)
    for row in picked:
        mask = masks[row]
        if mask.any():
            region |= mask
            score = np.maximum(score, np.where(mask, float(mean_map[mask].mean()), 0.0)).astype(np.float32)
    return region, score


def segment(
    query: np.ndarray,
    shots: list[np.ndarray],
    weights: list[np.ndarray],
    decode: Decode,
    max_points: int = MAX_POINTS,
) -> Found:
    """Find the region of one class on a query image from its shots.

    Args:
        query: float ``(g, g, D)``, the patch tokens of the query.
        shots: per shot, float ``(g, g, D)``, its patch tokens.
        weights: per shot, float ``(g, g)``, the share of each patch its mask covers.
        decode: SAM, from prompts of relative ``(x, y)`` points to one mask each on the working grid.
        max_points: the most point prompts.

    Returns:
        The region, the score of its pixels, the positive prior and the number of points.
    """
    side = query.shape[0]
    tokens = unit(query.reshape(-1, query.shape[2]))
    similarities = [unit(shot.reshape(-1, shot.shape[2])) @ tokens.T for shot in shots]
    flat = [weight.reshape(-1).astype(np.float32) for weight in weights]
    most, mean = prior(similarities, flat)
    _, neg_mean = prior(similarities, [1.0 - weight for weight in flat])
    half = (float(mean.max()) + float(mean.min())) / 2
    cross = scaled(mean * most)
    cleared = cross * ~(scaled(neg_mean) > cross)
    mean_map = stretch(mean.reshape(side, side))
    points = find_points(cleared.reshape(side, side), max_points)
    empty = np.zeros((WORK, WORK), dtype=bool)
    if not points.shape[0]:
        return Found(empty, np.zeros((WORK, WORK), np.float32), mean_map, 0)
    masks = decode(((points.astype(np.float32) + 0.5) / side)[:, None, :])
    hot = np.zeros(side * side, dtype=bool)
    hot[points[:, 1] * side + points[:, 0]] = True
    covered = np.stack([centres(mask, side).reshape(-1) & hot for mask in masks])
    labels = weak_components(covered[:, points[:, 1] * side + points[:, 0]])
    grids = np.stack([shares(mask, side) for mask in masks])
    joined, scores = grow(
        grids, labels, (mean * mean).reshape(side, side), (neg_mean * half).reshape(side, side)
    )
    marks = consistent(tokens @ tokens.T, grids, labels, joined, points)
    region, score = choose(masks, marks, scores, mean_map)
    return Found(region, score, mean_map, int(points.shape[0]))
