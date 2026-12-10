"""The statistics of ``sem-matching-frost``, NumPy only: a training-free classifier on frozen patch tokens.

The worker (``frost_regions.py``) turns every image into a grid of DINOv3 patch tokens; this module does
the rest, so it can be tested without torch. It follows the stages of FROST (Park, Apache-2.0,
github.com/jhpark-ai/FROST) with a simpler pipeline, written here: no flip augmentation of the support and
no candidate gate.

1. **Debias** (``positional_basis``, ``debias``): tokens are put on the unit sphere and the positional
   directions (the top singular directions of the tokens of a black image, which carry only position) are
   projected out.
2. **Whiten** (``whitener``): a within-class covariance, shrunk towards a scaled identity, whitens the
   tokens of the support and of the query, so the kernel below answers class differences.
3. **Density ratio** (``log_density``, ``choose_sigma``): each class against the rest; the support tokens of
   each side are a sample of a density on the sphere, estimated with a von Mises-Fisher (cosine) kernel
   whose bandwidth has the best leave-one-out margin on the support. A query patch has the log of the ratio
   of the two densities: above 0 it is the class (the Bayes boundary under equal priors).
4. **Smoothing** (``bilateral``): the ratio is smoothed over the grid by a random walk whose weights couple
   the token, the colour, the distance and the score of two patches.

``class_probabilities`` gives the probability of the class on the grid (a logistic of the smoothed ratio,
0.5 at the boundary). ``without`` drops the anchors of one support image from both densities, to score that
image leaving it out; the whitener and the bandwidth stay those of the whole support.
"""

import math
from dataclasses import dataclass, replace

import numpy as np

RANK_SHARE = 0.25  # the positional subspace is this share of the token length
SHRINKAGE = 0.95  # how far the within-class covariance is pulled towards a scaled identity
SIGMAS = (0.05, 0.10, 0.20, 0.50, 1.00)  # the bandwidths the leave-one-out margin chooses from
DEFAULT_SIGMA = 0.20
SIGMA_SAMPLE = 1500  # the support tokens of each side the bandwidth is chosen on
BLOCK = 20_000_000  # elements of a block of the similarity matrix
TAU_FEATURE = 0.20
TAU_COLOUR = 0.05
RADIUS = 16.0  # the window of the smoothing, in cells of the grid
TAU_SCORE = 1.0
ITERATIONS = 10
ALPHA = 0.70  # how much of the score comes from the neighbours
EPSILON = 1e-6


@dataclass(frozen=True)
class ClassModel:
    """What one class keeps to score a query: its whitened anchors, its whitener and its bandwidth.

    Attributes:
        fg: float32 ``(N_fg, D)`` unit anchors of the class.
        bg: float32 ``(N_bg, D)`` unit anchors of everything else.
        white: float32 ``(D, D)`` the whitener.
        sigma: the bandwidth of the kernel.
    """

    fg: np.ndarray
    bg: np.ndarray
    white: np.ndarray
    sigma: float


def normalise(rows: np.ndarray) -> np.ndarray:
    """Put rows on the unit sphere.

    Args:
        rows: ``(N, D)``.

    Returns:
        float32 ``(N, D)``; a zero row stays zero.
    """
    norm = np.linalg.norm(rows, axis=1, keepdims=True)
    result: np.ndarray = (rows / np.maximum(norm, EPSILON)).astype(np.float32)
    return result


def positional_basis(noise: np.ndarray) -> np.ndarray:
    """Find the positional directions from the tokens of an image with no content.

    Args:
        noise: float32 ``(N, D)`` tokens of a black image.

    Returns:
        float32 ``(D, rank)``, orthonormal columns; ``rank`` is ``RANK_SHARE`` of ``D``.
    """
    centred = normalise(noise)
    centred = centred - centred.mean(axis=0, keepdims=True)
    left, _, _ = np.linalg.svd(centred.T.astype(np.float64), full_matrices=False)
    rank = max(1, min(left.shape[1], round(RANK_SHARE * noise.shape[1])))
    result: np.ndarray = left[:, :rank].astype(np.float32)
    return result


def debias(tokens: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """Project the positional directions out of unit tokens.

    Args:
        tokens: ``(N, D)``.
        basis: ``(D, rank)`` from ``positional_basis``.

    Returns:
        float32 unit ``(N, D)``.
    """
    unit = normalise(tokens)
    return normalise(unit - (unit @ basis) @ basis.T)


def whitener(fg: np.ndarray, bg: np.ndarray) -> np.ndarray:
    """Give the matrix that whitens the within-class scatter of the support, shrunk towards an identity.

    Args:
        fg: ``(N_fg, D)`` debiased tokens of the class.
        bg: ``(N_bg, D)`` debiased tokens of the rest.

    Returns:
        float32 ``(D, D)``, symmetric.
    """
    dim = fg.shape[1]
    centred = [rows - rows.mean(axis=0, keepdims=True) for rows in (fg, bg)]
    scatter = sum(rows.T.astype(np.float64) @ rows.astype(np.float64) for rows in centred)
    scatter = scatter / max(fg.shape[0] + bg.shape[0] - 2, 1)
    scale = float(np.trace(scatter)) / dim
    shrunk = (1.0 - SHRINKAGE) * scatter + SHRINKAGE * scale * np.eye(dim)
    values, vectors = np.linalg.eigh(shrunk)
    inverse = 1.0 / np.sqrt(np.maximum(values, EPSILON))
    result: np.ndarray = ((vectors * inverse) @ vectors.T).astype(np.float32)
    return result


def log_density(rows: np.ndarray, anchors: np.ndarray, sigma: float, leave_out: bool = False) -> np.ndarray:
    """Give the log of a von Mises-Fisher kernel density of the anchors at each row.

    Args:
        rows: ``(N, D)`` unit tokens.
        anchors: ``(M, D)`` unit anchors.
        sigma: the bandwidth.
        leave_out: ``rows`` are the anchors themselves: each leaves itself out.

    Returns:
        float64 ``(N,)``: ``log mean_i exp((<row, anchor_i> - 1) / sigma)``.
    """
    count = anchors.shape[0] - (1 if leave_out else 0)
    step = max(1, BLOCK // max(anchors.shape[0], 1))
    parts = []
    for start in range(0, rows.shape[0], step):
        block = (rows[start : start + step] @ anchors.T - 1.0) / max(sigma, EPSILON)
        if leave_out:
            block[np.arange(block.shape[0]), start + np.arange(block.shape[0])] = -np.inf
        top = block.max(axis=1, keepdims=True)
        parts.append((top[:, 0] + np.log(np.exp(block - top).sum(axis=1))).astype(np.float64))
    return np.concatenate(parts) - math.log(max(count, 1))


def margin(fg: np.ndarray, bg: np.ndarray, sigma: float) -> float:
    """Measure how well a bandwidth separates the support: the mean ratio on the class minus on the rest.

    Args:
        fg: ``(N_fg, D)`` unit anchors of the class.
        bg: ``(N_bg, D)`` unit anchors of the rest.
        sigma: the bandwidth.

    Returns:
        The margin, leaving each token out of its own density.
    """
    if fg.shape[0] < 2 or bg.shape[0] < 2:
        return 0.0
    on_class = log_density(fg, fg, sigma, True) - log_density(fg, bg, sigma)
    on_rest = log_density(bg, fg, sigma) - log_density(bg, bg, sigma, True)
    return float(on_class.mean() - on_rest.mean())


def choose_sigma(fg: np.ndarray, bg: np.ndarray, seed: int) -> float:
    """Choose the bandwidth with the best leave-one-out margin, on a sample of the support.

    Args:
        fg: ``(N_fg, D)`` unit anchors of the class.
        bg: ``(N_bg, D)`` unit anchors of the rest.
        seed: the seed of the sample.

    Returns:
        A bandwidth of ``SIGMAS`` (``DEFAULT_SIGMA`` when a side has fewer than two tokens).
    """
    if fg.shape[0] < 2 or bg.shape[0] < 2:
        return DEFAULT_SIGMA
    rng = np.random.default_rng(seed)
    sample = [
        rows
        if rows.shape[0] <= SIGMA_SAMPLE
        else rows[rng.choice(rows.shape[0], SIGMA_SAMPLE, replace=False)]
        for rows in (fg, bg)
    ]
    scores = [margin(sample[0], sample[1], sigma) for sigma in SIGMAS]
    return SIGMAS[int(np.argmax(scores))]


def build_model(fg: np.ndarray, bg: np.ndarray, basis: np.ndarray, seed: int) -> ClassModel | None:
    """Prepare one class from the raw tokens of the support.

    Args:
        fg: ``(N_fg, D)`` raw tokens of the class.
        bg: ``(N_bg, D)`` raw tokens of the rest.
        basis: the positional basis.
        seed: the seed of the bandwidth sample.

    Returns:
        The model, or None when the class or the rest has no token.
    """
    if not fg.shape[0] or not bg.shape[0]:
        return None
    clean = [debias(rows, basis) for rows in (fg, bg)]
    white = whitener(clean[0], clean[1])
    anchors = [normalise(rows @ white) for rows in clean]
    return ClassModel(anchors[0], anchors[1], white, choose_sigma(anchors[0], anchors[1], seed))


def bilateral(ratio: np.ndarray, tokens: np.ndarray, colour: np.ndarray, grid: tuple[int, int]) -> np.ndarray:
    """Smooth the ratio over the grid with a random walk on a graph of patches.

    Args:
        ratio: float ``(N,)`` the log ratio of each patch.
        tokens: ``(N, D)`` unit tokens (before the whitening).
        colour: ``(N, 3)`` mean colour of each patch in 0 to 1.
        grid: ``(h, w)`` with ``h * w == N``.

    Returns:
        float64 ``(N,)`` the smoothed ratio.
    """
    rows, cols = np.divmod(np.arange(ratio.shape[0]), grid[1])
    far = np.hypot(rows[:, None] - rows[None, :], cols[:, None] - cols[None, :]) > RADIUS
    colour_gap = ((colour[:, None, :] - colour[None, :, :]) ** 2).sum(axis=-1)
    score = ratio / (ratio.std() + EPSILON)
    weight = np.exp(((tokens @ tokens.T) - 1.0) / TAU_FEATURE) * np.exp(-colour_gap / TAU_COLOUR)
    weight *= np.exp(-((score[:, None] - score[None, :]) ** 2) / TAU_SCORE)
    weight[far] = 0.0
    np.fill_diagonal(weight, 0.0)
    walk = weight / np.maximum(weight.sum(axis=1, keepdims=True), EPSILON)
    smooth = ratio.astype(np.float64)
    for _ in range(ITERATIONS):
        smooth = (1.0 - ALPHA) * ratio + ALPHA * (walk @ smooth)
    return smooth


def class_probabilities(
    model: ClassModel, tokens: np.ndarray, basis: np.ndarray, colour: np.ndarray, grid: tuple[int, int]
) -> np.ndarray:
    """Give the probability of the class at every patch of a query.

    Args:
        model: the class (``build_model``).
        tokens: ``(h * w, D)`` raw tokens of the query.
        basis: the positional basis.
        colour: ``(h * w, 3)`` mean colour of each patch in 0 to 1.
        grid: ``(h, w)``.

    Returns:
        float32 ``(h, w)`` in 0 to 1; 0.5 is the boundary.
    """
    target = normalise(debias(tokens, basis) @ model.white)
    ratio = log_density(target, model.fg, model.sigma) - log_density(target, model.bg, model.sigma)
    smooth = bilateral(ratio, normalise(tokens), colour, grid)
    spread = float(smooth.std()) + EPSILON
    result: np.ndarray = (1.0 / (1.0 + np.exp(-np.clip(smooth / spread, -30.0, 30.0)))).astype(np.float32)
    return result.reshape(grid)


def without(model: ClassModel, fg_kept: np.ndarray, bg_kept: np.ndarray) -> ClassModel | None:
    """Give the model of a class with only some of its anchors (without those of a support image left out).

    Args:
        model: the class (``build_model``).
        fg_kept: bool ``(N_fg,)``, the anchors of the class that stay.
        bg_kept: bool ``(N_bg,)``, the anchors of the rest that stay.

    Returns:
        The model with the same whitener and bandwidth, or None when the class or the rest has no anchor left.
    """
    if not fg_kept.any() or not bg_kept.any():
        return None
    return replace(model, fg=model.fg[fg_kept], bg=model.bg[bg_kept])


def kept_rows(labels: np.ndarray, size: int, seed: int) -> np.ndarray:
    """Choose at most ``size`` support tokens to keep, the same room for every label.

    A small label keeps all of its own tokens.

    Args:
        labels: int ``(N,)``.
        size: the most tokens to keep.
        seed: the seed of the sample.

    Returns:
        The sorted positions of the kept rows (all of them when ``N <= size``).
    """
    if labels.shape[0] <= size:
        return np.arange(labels.shape[0])
    rng = np.random.default_rng(seed)
    groups = {int(label): np.flatnonzero(labels == label) for label in np.unique(labels)}
    room: dict[int, int] = {}
    left = size
    for label in sorted(groups, key=lambda item: groups[item].size):
        room[label] = min(groups[label].size, left // (len(groups) - len(room)))
        left -= room[label]
    kept = np.concatenate(
        [np.sort(rng.choice(groups[label], room[label], replace=False)) for label in groups]
    )
    kept.sort()
    return kept
