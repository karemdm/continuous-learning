"""The dense head of ``sem-memory-dense``, NumPy only: patch labels, the fit, the thresholds and the edges.

The worker (``dense_regions.py``) turns every image into a grid of DINOv2 patch tokens; this module does the
rest, so it can be tested without torch:

- **Patch labels** (``patch_fractions``, ``patch_labels``): the class map of an image (0 the background, then
  the classes of the job; the later object wins where two overlap) is pooled into the patch grid as the share
  of each class in each patch. A patch learns the class that covers at least ``patch_label_threshold`` of it;
  a more mixed patch is left out. Every image of the dataset view is marked complete, so its background is a
  real negative.
- **Head** (``fit_head``, ``head_probs``): a softmax over the background and the classes, a logistic
  regression, a one-layer MLP (both fitted by Adam with a small weight decay) or the prototypes of the labels
  (the mean token of each label, nothing fitted), on the standardised tokens. Each
  class weighs by the inverse of its share of the patches (class imbalance; capped at ``MAX_CLASS_WEIGHT``).
- **Thresholds** (``calibrate``, ``remap``): on the support only, the images are split in folds by image, a
  head is fitted without each fold and scores it; each class keeps the threshold with the best patch IoU. The
  probabilities are then remapped, piecewise linear and monotone, so that the threshold of a class falls at
  0.5: the core's region threshold of 0.5 applies the threshold each class chose.
- **Leave one out** (``prototype_sums``, ``prototype_without``): the prototype head is built again without
  the patches of one support image from the sums of the support, so the standardisation and the prototypes
  are exactly those of the other images; the thresholds stay those of the whole support.
- **Edges** (``refine``): optional; the probabilities are stretched bilinearly to a grid ``EDGE_SCALE`` times
  finer and passed through a guided filter on the grey image, so a region follows the edges of the image.
"""

from dataclasses import dataclass

import numpy as np

LOGISTIC = "logistic"
MLP = "mlp"
PROTOTYPE = "prototype"  # no fitting: the mean token of each label (``prototype_layers``)
PROTOTYPE_SHARPNESS = 10.0  # the softmax of the prototype head is this many times the mean cosine gap
HIDDEN = 128  # the width of the hidden layer of the MLP
STEPS = {LOGISTIC: 300, MLP: 200}
BATCH = 4096  # patches per step of the MLP (the logistic head uses them all)
LEARNING_RATE = 0.01
WEIGHT_DECAY = 1e-4
MAX_CLASS_WEIGHT = 20.0
FOLDS = 3
THRESHOLDS = np.round(np.arange(0.1, 0.91, 0.05), 2)
DEFAULT_THRESHOLD = 0.5
EDGE_SCALE = 4  # the refined grid is this many times finer than the patch grid
EDGE_RADIUS = 2  # cells of the refined grid
EDGE_EPS = 1e-3
SUM_ROWS = 8192  # tokens summed at a time in double precision (``sums_of``)


@dataclass(frozen=True)
class Head:
    """A fitted head: standardisation, layers and the threshold of each class.

    Attributes:
        mean: float32 ``(D,)``, the mean of the training tokens.
        scale: float32 ``(D,)``, their standard deviation (at least a small epsilon).
        weights: the layers, ``(w1, b1)`` for the logistic head, ``(w1, b1, w2, b2)`` for the MLP.
        thresholds: float32 ``(C,)``, the threshold of each class (not of the background).
    """

    mean: np.ndarray
    scale: np.ndarray
    weights: tuple[np.ndarray, ...]
    thresholds: np.ndarray

    @property
    def kind(self) -> str:
        """Give the kind of head.

        Returns:
            ``logistic`` or ``mlp``.
        """
        return LOGISTIC if len(self.weights) == 2 else MLP


@dataclass(frozen=True)
class Prototypes:
    """The sums of the support a prototype head is built from, to build it again without one support image.

    Attributes:
        tokens: float32 ``(N, D)``, the labelled patches (not copied).
        labels: int ``(N,)``, 0 the background, ``i + 1`` the class ``i``.
        owners: int ``(N,)``, the support image of each patch.
        sums: float64 ``(count, D)``, the sum of the tokens of each label.
        squares: float64 ``(D,)``, the sum of the squares of all the tokens.
        counts: int64 ``(count,)``, the patches of each label.
    """

    tokens: np.ndarray
    labels: np.ndarray
    owners: np.ndarray
    sums: np.ndarray
    squares: np.ndarray
    counts: np.ndarray


def patch_fractions(class_map: np.ndarray, grid: tuple[int, int], count: int) -> np.ndarray:
    """Pool a class map into the share of each class in each patch.

    Args:
        class_map: integers ``(H, W)``, 0 the background and 1 to ``count - 1`` the classes.
        grid: the patch grid ``(h, w)``.
        count: the number of labels, background included.

    Returns:
        float32 ``(h, w, count)``; each patch sums to 1. A patch with no pixel (an image smaller than the
        grid) takes the label of the pixel nearest its centre.
    """
    height, width = class_map.shape
    rows = (np.arange(height) * grid[0]) // height
    columns = (np.arange(width) * grid[1]) // width
    cells = (rows[:, None] * grid[1] + columns[None, :]).ravel()
    keys = cells * count + class_map.ravel().astype(np.int64)
    counts = np.bincount(keys, minlength=grid[0] * grid[1] * count).reshape(grid[0], grid[1], count)
    totals = counts.sum(axis=2, keepdims=True)
    fractions = counts / np.maximum(totals, 1)
    empty = totals[..., 0] == 0
    if empty.any():
        centre_rows = np.minimum(((np.arange(grid[0]) + 0.5) * height / grid[0]).astype(int), height - 1)
        centre_columns = np.minimum(((np.arange(grid[1]) + 0.5) * width / grid[1]).astype(int), width - 1)
        nearest = class_map[centre_rows[:, None], centre_columns[None, :]]
        fractions[empty] = np.eye(count)[nearest[empty]]
    result: np.ndarray = fractions.astype(np.float32)
    return result


def patch_labels(fractions: np.ndarray, threshold: float) -> np.ndarray:
    """Give each patch the label that covers enough of it.

    Args:
        fractions: float32 ``(..., count)``.
        threshold: the least share of the winning label.

    Returns:
        int64 ``(...)``: the label, or -1 for a patch left out (no label covers ``threshold`` of it).
    """
    best = fractions.argmax(axis=-1)
    enough = fractions.max(axis=-1) >= threshold - 1e-6
    result: np.ndarray = np.where(enough, best, -1).astype(np.int64)
    return result


def class_weights(labels: np.ndarray, count: int) -> np.ndarray:
    """Weigh each label by the inverse of its share of the patches.

    Args:
        labels: int ``(N,)`` in 0 to ``count - 1``.
        count: the number of labels.

    Returns:
        float32 ``(count,)``, the mean weight of the patches being 1; a label with no patch weighs 0.
    """
    found = np.bincount(labels, minlength=count).astype(np.float64)
    present = found > 0
    weights = np.zeros(count)
    weights[present] = labels.size / (present.sum() * found[present])
    weights = np.minimum(weights, MAX_CLASS_WEIGHT * weights[present].min())
    weights *= labels.size / max(float((weights[labels]).sum()), 1e-12)
    result: np.ndarray = weights.astype(np.float32)
    return result


def softmax(logits: np.ndarray) -> np.ndarray:
    """Turn logits into probabilities, row by row.

    Args:
        logits: float ``(N, K)``.

    Returns:
        float32 ``(N, K)``, each row summing to 1.
    """
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    result: np.ndarray = (exp / exp.sum(axis=1, keepdims=True)).astype(np.float32)
    return result


def forward(weights: tuple[np.ndarray, ...], x: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    """Run the layers of a head on standardised tokens.

    Args:
        weights: the layers.
        x: float32 ``(N, D)``.

    Returns:
        The logits ``(N, K)`` and the hidden activations (None for the logistic head).
    """
    if len(weights) == 2:
        return x @ weights[0] + weights[1], None
    hidden = np.maximum(x @ weights[0] + weights[1], 0.0)
    return hidden @ weights[2] + weights[3], hidden


def gradients(
    weights: tuple[np.ndarray, ...], x: np.ndarray, targets: np.ndarray, sample: np.ndarray
) -> tuple[np.ndarray, ...]:
    """Give the gradients of the weighted cross-entropy (with weight decay) of a batch.

    Args:
        weights: the layers.
        x: float32 ``(N, D)``.
        targets: one-hot float32 ``(N, K)``.
        sample: float32 ``(N,)``, the weight of each patch.

    Returns:
        One gradient per layer, in the order of ``weights``.
    """
    logits, hidden = forward(weights, x)
    delta = (softmax(logits) - targets) * (sample / max(float(sample.sum()), 1e-12))[:, None]
    if hidden is None:
        return (x.T @ delta + WEIGHT_DECAY * weights[0], delta.sum(axis=0))
    back = (delta @ weights[2].T) * (hidden > 0)
    return (
        x.T @ back + WEIGHT_DECAY * weights[0],
        back.sum(axis=0),
        hidden.T @ delta + WEIGHT_DECAY * weights[2],
        delta.sum(axis=0),
    )


def initial_weights(kind: str, dim: int, count: int, rng: np.random.Generator) -> tuple[np.ndarray, ...]:
    """Give the starting layers of a head.

    Args:
        kind: ``logistic`` or ``mlp``.
        dim: the length of a token.
        count: the number of labels.
        rng: the random generator.

    Returns:
        Zeros for the logistic head; He-initialised layers for the MLP.
    """
    if kind == LOGISTIC:
        return (np.zeros((dim, count), np.float32), np.zeros(count, np.float32))
    return (
        (rng.standard_normal((dim, HIDDEN)) * np.sqrt(2.0 / dim)).astype(np.float32),
        np.zeros(HIDDEN, np.float32),
        (rng.standard_normal((HIDDEN, count)) * np.sqrt(1.0 / HIDDEN)).astype(np.float32),
        np.zeros(count, np.float32),
    )


def fit_layers(x: np.ndarray, labels: np.ndarray, count: int, kind: str, seed: int) -> tuple[np.ndarray, ...]:
    """Fit the layers of a head on standardised tokens with Adam.

    Args:
        x: float32 ``(N, D)``.
        labels: int ``(N,)`` in 0 to ``count - 1``.
        count: the number of labels.
        kind: ``logistic``, ``mlp`` or ``prototype``.
        seed: the seed of the initial layers and of the batches.

    Returns:
        The fitted layers.
    """
    if kind == PROTOTYPE:
        return prototype_layers(x, labels, count)
    rng = np.random.default_rng(seed)
    weights = list(initial_weights(kind, x.shape[1], count, rng))
    targets = np.eye(count, dtype=np.float32)[labels]
    sample = class_weights(labels, count)[labels]
    first = [np.zeros_like(item) for item in weights]
    second = [np.zeros_like(item) for item in weights]
    for step in range(1, STEPS[kind] + 1):
        batch = (
            slice(None) if kind == LOGISTIC or len(x) <= BATCH else rng.choice(len(x), BATCH, replace=False)
        )
        found = gradients(tuple(weights), x[batch], targets[batch], sample[batch])
        for index, gradient in enumerate(found):
            first[index] = 0.9 * first[index] + 0.1 * gradient
            second[index] = 0.999 * second[index] + 0.001 * gradient * gradient
            corrected = first[index] / (1 - 0.9**step)
            spread = np.sqrt(second[index] / (1 - 0.999**step)) + 1e-8
            weights[index] = (weights[index] - LEARNING_RATE * corrected / spread).astype(np.float32)
    return tuple(weights)


def prototype_layers(x: np.ndarray, labels: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray]:
    """Give the layers of a prototype head: each label is the mean token of its patches, nothing is fitted.

    The logit of a label is the sharpened, scaled negative squared distance to its prototype, which is linear
    in the token (so the layers are those of a logistic head). A label with no patch gets a very low bias.

    Args:
        x: float32 ``(N, D)``, standardised.
        labels: int ``(N,)`` in 0 to ``count - 1``.
        count: the number of labels.

    Returns:
        ``(w1 (D, count), b1 (count,))``.
    """
    dim = x.shape[1]
    centres = np.zeros((count, dim), np.float32)
    present = np.zeros(count, bool)
    for label in range(count):
        found = labels == label
        if found.any():
            centres[label] = x[found].mean(axis=0)
            present[label] = True
    return prototype_weights(centres, present)


def prototype_weights(centres: np.ndarray, present: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Turn the prototypes of the labels into the layers of a linear head (``prototype_layers``).

    Args:
        centres: float ``(count, D)``, the prototype of each label on the standardised tokens.
        present: bool ``(count,)``, the labels that have a patch (the others get a very low bias).

    Returns:
        ``(w1 (D, count), b1 (count,))``, float32.
    """
    scale = PROTOTYPE_SHARPNESS / centres.shape[1]
    bias = -0.5 * (centres * centres).sum(axis=1) * scale
    bias[~present] = -1e4
    return (centres.T * scale).astype(np.float32), bias.astype(np.float32)


def sums_of(tokens: np.ndarray, labels: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray]:
    """Give the sum of the tokens of each label and the sum of their squares, in double precision.

    The tokens are read ``SUM_ROWS`` at a time, so no double-precision copy of them all is made.

    Args:
        tokens: float32 ``(N, D)``.
        labels: int ``(N,)`` in 0 to ``count - 1``.
        count: the number of labels.

    Returns:
        float64 ``(count, D)`` and float64 ``(D,)``.
    """
    sums = np.zeros((count, tokens.shape[1]), np.float64)
    squares = np.zeros(tokens.shape[1], np.float64)
    for start in range(0, len(tokens), SUM_ROWS):
        part = tokens[start : start + SUM_ROWS].astype(np.float64)
        found = labels[start : start + SUM_ROWS]
        squares += (part * part).sum(axis=0)
        for label in np.unique(found):
            sums[label] += part[found == label].sum(axis=0)
    return sums, squares


def prototype_sums(tokens: np.ndarray, labels: np.ndarray, owners: np.ndarray, count: int) -> Prototypes:
    """Give the sums a prototype head is built from, to build it again without one support image.

    Args:
        tokens: float32 ``(N, D)``, the labelled patches of the support (kept, not copied).
        labels: int ``(N,)`` in 0 to ``count - 1``.
        owners: int ``(N,)``, the support image of each patch.
        count: the number of labels.

    Returns:
        The sums.
    """
    sums, squares = sums_of(tokens, labels, count)
    counts = np.bincount(labels, minlength=count).astype(np.int64)
    return Prototypes(tokens, labels, owners, sums, squares, counts)


def prototype_without(prototypes: Prototypes, owner: int, thresholds: np.ndarray) -> Head | None:
    """Build the prototype head without the patches of one support image, as ``fit_head`` would on the rest.

    The standardisation and the prototypes come from the sums of the support minus those of the image, so
    they are exactly those of the other images (up to rounding); only the thresholds are given.

    Args:
        prototypes: the sums of the support (``prototype_sums``).
        owner: the support image left out.
        thresholds: float32 ``(count - 1,)``, the thresholds of the head of the whole support.

    Returns:
        The head, or None when no patch of another image is left.
    """
    rows = prototypes.owners == owner
    count = len(prototypes.counts)
    own_sums, own_squares = sums_of(prototypes.tokens[rows], prototypes.labels[rows], count)
    counts = prototypes.counts - np.bincount(prototypes.labels[rows], minlength=count)
    left = int(counts.sum())
    if not left:
        return None
    sums = prototypes.sums - own_sums
    mean = sums.sum(axis=0) / left
    variance = np.maximum((prototypes.squares - own_squares) / left - mean * mean, 0.0)
    scale = np.maximum(np.sqrt(variance), 1e-6)
    present = counts > 0
    centres = np.zeros_like(sums)
    centres[present] = (sums[present] / counts[present, None] - mean) / scale
    return Head(
        mean.astype(np.float32), scale.astype(np.float32), prototype_weights(centres, present), thresholds
    )


def standardise(tokens: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Give the mean and the spread of tokens.

    Args:
        tokens: float32 ``(N, D)``.

    Returns:
        float32 ``(D,)`` mean and ``(D,)`` standard deviation (at least 1e-6).
    """
    mean = tokens.mean(axis=0).astype(np.float32)
    scale = np.maximum(tokens.std(axis=0), 1e-6).astype(np.float32)
    return mean, scale


def fit_head(
    tokens: np.ndarray, labels: np.ndarray, count: int, kind: str, seed: int, owners: np.ndarray | None = None
) -> Head:
    """Fit a head on labelled patches and choose the threshold of each class on the support.

    Args:
        tokens: float32 ``(N, D)``, the patches with a label.
        labels: int ``(N,)`` in 0 to ``count - 1`` (0 the background).
        count: the number of labels.
        kind: ``logistic`` or ``mlp``.
        seed: the seed.
        owners: int ``(N,)``, the image of each patch, for the folds of the thresholds (None: no folds,
            every threshold is 0.5).

    Returns:
        The head.
    """
    mean, scale = standardise(tokens)
    x = (tokens - mean) / scale
    weights = fit_layers(x, labels, count, kind, seed)
    thresholds = calibrate(x, labels, count, kind, seed, owners)
    return Head(mean, scale, weights, thresholds)


def calibrate(
    x: np.ndarray, labels: np.ndarray, count: int, kind: str, seed: int, owners: np.ndarray | None
) -> np.ndarray:
    """Choose the threshold of each class on the support, each fold scored by a head fitted without it.

    Args:
        x: float32 ``(N, D)``, standardised.
        labels: int ``(N,)``.
        count: the number of labels.
        kind: the kind of head.
        seed: the seed.
        owners: the image of each patch (None, or fewer than two images: every threshold is 0.5).

    Returns:
        float32 ``(count - 1,)``, the threshold of each class.
    """
    default = np.full(count - 1, DEFAULT_THRESHOLD, np.float32)
    if owners is None:
        return default
    images = np.unique(owners)
    if images.size < 2:
        return default
    fold_of_image = {int(image): index % FOLDS for index, image in enumerate(images)}
    folds = np.array([fold_of_image[int(image)] for image in owners])
    scored = np.zeros((len(x), count), np.float32)
    seen = np.zeros(len(x), bool)
    for fold in np.unique(folds):
        held = folds == fold
        if not (~held).any() or np.unique(labels[~held]).size < 2:
            continue
        weights = fit_layers(x[~held], labels[~held], count, kind, seed)
        scored[held] = softmax(forward(weights, x[held])[0])
        seen[held] = True
    if not seen.any():
        return default
    return choose_thresholds(scored[seen], labels[seen], count)


def choose_thresholds(probs: np.ndarray, labels: np.ndarray, count: int) -> np.ndarray:
    """Keep, for each class, the threshold with the best patch IoU.

    Args:
        probs: float32 ``(N, count)``.
        labels: int ``(N,)``.
        count: the number of labels.

    Returns:
        float32 ``(count - 1,)``; a class with no patch keeps 0.5.
    """
    chosen = np.full(count - 1, DEFAULT_THRESHOLD, np.float32)
    for label in range(1, count):
        truth = labels == label
        if not truth.any():
            continue
        guesses = probs[:, label][None, :] >= THRESHOLDS[:, None]
        union = (guesses | truth[None, :]).sum(axis=1)
        scores = (guesses & truth[None, :]).sum(axis=1) / np.maximum(union, 1)
        chosen[label - 1] = THRESHOLDS[int(np.argmax(scores))]
    return chosen


def head_probs(head: Head, tokens: np.ndarray) -> np.ndarray:
    """Give the probability of each class of each patch, remapped so its threshold falls at 0.5.

    Args:
        head: the head.
        tokens: float32 ``(N, D)``.

    Returns:
        float32 ``(N, C)``, the classes only (the background is left out), in 0 to 1.
    """
    probs = softmax(forward(head.weights, (tokens - head.mean) / head.scale)[0])[:, 1:]
    return remap(probs, head.thresholds)


def remap(probs: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """Move each threshold to 0.5, linearly on each side, keeping 0 and 1 in place.

    Args:
        probs: float ``(N, C)`` in 0 to 1.
        thresholds: ``(C,)`` in 0 to 1 (exclusive).

    Returns:
        float32 ``(N, C)`` in 0 to 1, in the same order as ``probs`` within a class.
    """
    low = 0.5 * probs / thresholds
    high = 0.5 + 0.5 * (probs - thresholds) / (1.0 - thresholds)
    result: np.ndarray = np.clip(np.where(probs < thresholds, low, high), 0.0, 1.0).astype(np.float32)
    return result


def bilinear(planes: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Stretch planes to a size with bilinear interpolation (cell centres aligned).

    Args:
        planes: float ``(C, h, w)``.
        size: ``(height, width)`` of the result.

    Returns:
        float32 ``(C, height, width)``.
    """
    height, width = planes.shape[1:]
    rows = np.clip((np.arange(size[0]) + 0.5) * height / size[0] - 0.5, 0, height - 1)
    columns = np.clip((np.arange(size[1]) + 0.5) * width / size[1] - 0.5, 0, width - 1)
    top, left = np.floor(rows).astype(int), np.floor(columns).astype(int)
    bottom, right = np.minimum(top + 1, height - 1), np.minimum(left + 1, width - 1)
    down, across = (rows - top)[:, None], (columns - left)[None, :]
    upper = planes[:, top][:, :, left] * (1 - across) + planes[:, top][:, :, right] * across
    lower = planes[:, bottom][:, :, left] * (1 - across) + planes[:, bottom][:, :, right] * across
    result: np.ndarray = (upper * (1 - down) + lower * down).astype(np.float32)
    return result


def box_mean(values: np.ndarray, radius: int) -> np.ndarray:
    """Average over a square window, smaller at the border.

    Args:
        values: float ``(..., H, W)``.
        radius: the half side of the window.

    Returns:
        float64 of the same shape.
    """
    padded = np.pad(values, [(0, 0)] * (values.ndim - 2) + [(1, 0), (1, 0)]).astype(np.float64)
    table = padded.cumsum(axis=-2).cumsum(axis=-1)
    height, width = values.shape[-2:]
    top = np.clip(np.arange(height) - radius, 0, height)
    bottom = np.clip(np.arange(height) + radius + 1, 0, height)
    left = np.clip(np.arange(width) - radius, 0, width)
    right = np.clip(np.arange(width) + radius + 1, 0, width)
    total = (
        table[..., bottom[:, None], right[None, :]]
        - table[..., top[:, None], right[None, :]]
        - table[..., bottom[:, None], left[None, :]]
        + table[..., top[:, None], left[None, :]]
    )
    area = (bottom - top)[:, None] * (right - left)[None, :]
    result: np.ndarray = total / area
    return result


def refine(probs: np.ndarray, guide: np.ndarray) -> np.ndarray:
    """Stretch the probabilities to the grid of the guide and fit their edges to it (guided filter).

    Args:
        probs: float ``(C, h, w)`` in 0 to 1.
        guide: float ``(H, W)`` in 0 to 1, the grey image at the refined size.

    Returns:
        float32 ``(C, H, W)`` in 0 to 1.
    """
    stretched = bilinear(probs, guide.shape)
    mean_guide = box_mean(guide, EDGE_RADIUS)
    variance = box_mean(guide * guide, EDGE_RADIUS) - mean_guide**2
    mean_probs = box_mean(stretched, EDGE_RADIUS)
    covariance = box_mean(stretched * guide, EDGE_RADIUS) - mean_probs * mean_guide
    slope = covariance / (variance + EDGE_EPS)
    offset = mean_probs - slope * mean_guide
    filtered = box_mean(slope, EDGE_RADIUS) * guide + box_mean(offset, EDGE_RADIUS)
    result: np.ndarray = np.clip(filtered, 0.0, 1.0).astype(np.float32)
    return result


def head_arrays(head: Head) -> dict[str, np.ndarray]:
    """Give the arrays to save a head in a ``.npz``.

    Args:
        head: the head.

    Returns:
        Name to array.
    """
    layers = {f"w{index}": item for index, item in enumerate(head.weights)}
    return {"mean": head.mean, "scale": head.scale, "thresholds": head.thresholds, **layers}


def head_of(arrays: dict[str, np.ndarray]) -> Head:
    """Rebuild a head from the arrays of ``head_arrays``.

    Args:
        arrays: name to array.

    Returns:
        The head.
    """
    count = sum(1 for name in arrays if name.startswith("w") and name[1:].isdigit())
    weights = tuple(np.asarray(arrays[f"w{index}"], np.float32) for index in range(count))
    return Head(
        np.asarray(arrays["mean"], np.float32),
        np.asarray(arrays["scale"], np.float32),
        weights,
        np.asarray(arrays["thresholds"], np.float32),
    )
