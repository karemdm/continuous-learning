"""The greedy coreset of the PatchCore worker (``ano-patchcore``), NumPy only.

PatchCore keeps every patch of every Normal image in a memory bank and shrinks it with a greedy k-centre
subsampling: starting from one patch, it adds again and again the patch farthest from the ones already chosen,
so the chosen patches cover the space of the Normal patches. The distances are computed on a random projection
of the patches to a few dimensions (``PROJECTED_DIM``), which keeps the choice cheap and almost the same
(Johnson-Lindenstrauss, as in the PatchCore paper).
"""

import numpy as np

PROJECTED_DIM = 128  # the width of the random projection the distances are computed on
MIN_ROWS = 1024  # a coreset never has fewer rows than this (or the whole bank when it is smaller)


def target_count(total: int, ratio: float) -> int:
    """Say how many rows the coreset keeps.

    Args:
        total: the rows of the full bank.
        ratio: the share of the bank to keep, from 0 to 1.

    Returns:
        ``ratio`` of the rows, at least ``MIN_ROWS`` and at most ``total``.
    """
    return int(min(total, max(MIN_ROWS, int(np.ceil(total * min(1.0, max(0.0, ratio)))))))


def greedy_coreset(features: np.ndarray, count: int, seed: int = 0) -> np.ndarray:
    """Choose ``count`` rows that cover the others: the greedy k-centre selection.

    Args:
        features: float32 ``(N, D)``.
        count: how many rows to choose.
        seed: the seed of the projection and of the first row.

    Returns:
        int64 ``(min(count, N),)``, the chosen rows in the order they were chosen (all rows, in order, when
        ``count`` is at least ``N``).
    """
    total = int(features.shape[0])
    if count >= total:
        return np.arange(total, dtype=np.int64)
    generator = np.random.default_rng(seed)
    if features.shape[1] > PROJECTED_DIM:
        matrix = generator.standard_normal((features.shape[1], PROJECTED_DIM)).astype(np.float32)
        projected = features.astype(np.float32) @ matrix
    else:
        projected = features.astype(np.float32)
    chosen = np.zeros(count, dtype=np.int64)
    chosen[0] = int(generator.integers(total))
    nearest = np.full(total, np.inf, dtype=np.float32)
    for position in range(1, count):
        difference = projected - projected[chosen[position - 1]]
        nearest = np.minimum(nearest, np.einsum("ij,ij->i", difference, difference))
        chosen[position] = int(np.argmax(nearest))
    return chosen
