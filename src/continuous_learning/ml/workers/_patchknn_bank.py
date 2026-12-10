"""The bank of ``sem-matching-patchknn``, NumPy only: a stratified sample of labelled patches, the k-NN vote.

The worker (``patchknn_regions.py``) turns every image into a grid of DINOv2 patch tokens; this module keeps
the labelled patches of the support in a bank and gives each patch of a new image a probability per class:

- **Bank** (``build_bank``): the tokens are L2-normalised, so the dot product is the cosine similarity. When
  the support has more patches than ``bank_size`` (or than the memory budget allows, ``BANK_BYTES``), a
  stratified sample is kept: every label gets the same room, a label with fewer patches keeps all of them and
  its unused room goes to the others. The sample is deterministic for a seed.
- **Vote** (``vote``): the ``k`` most similar bank patches of a query patch vote for their label, each with
  ``exp(similarity / TEMPERATURE)``, scaled by the inverse share of its label in the support (the background
  would otherwise drown a small class). The votes are normalised to a probability per label. The query is
  processed in chunks, so the table of similarities stays under ``CHUNK_BYTES``.
- **Thresholds** (``calibrate``): on the support only, the images are split in folds by image, a bank built
  without each fold votes for it, and each class keeps the threshold with the best patch IoU (the same rule
  as the dense head, ``_dense_head.choose_thresholds``). The probabilities are remapped so that the threshold
  of a class falls at 0.5.
- **Leave one out** (``Bank.without``): while fitting, the bank knows the support image of each of its
  patches, so a support image can be scored with the bank minus its own patches (they do not vote). The
  weights of the labels and the thresholds stay those of the whole support.
"""

from dataclasses import dataclass, replace

import _dense_head
import numpy as np

TEMPERATURE = 0.05  # of the similarity weights of the vote
BANK_BYTES = 1024**3  # the most memory the tokens of the bank may take (float16)
CHUNK_BYTES = 64 * 1024**2  # the most memory the similarities of a chunk of queries may take (float32)
FOLDS = _dense_head.FOLDS


@dataclass(frozen=True)
class Bank:
    """The labelled patches kept and the threshold of each class.

    Attributes:
        tokens: float16 ``(N, D)``, L2-normalised.
        labels: int64 ``(N,)``, 0 the background, ``i + 1`` the class ``i``.
        weights: float32 ``(C + 1,)``, the weight of the vote of each label.
        thresholds: float32 ``(C,)``, the threshold of each class (not of the background).
        owners: int64 ``(N,)``, the support image of each patch while fitting; None for a bank read from
            ``bank.npz`` (it is not saved).
        skip: bool ``(N,)``, the patches that do not vote (those of a support image left out), or None.
    """

    tokens: np.ndarray
    labels: np.ndarray
    weights: np.ndarray
    thresholds: np.ndarray
    owners: np.ndarray | None = None
    skip: np.ndarray | None = None

    def without(self, owner: int) -> "Bank":
        """Give the bank that scores one support image: its own patches do not vote, nothing is copied.

        Args:
            owner: the support image (its position in the dataset view).

        Returns:
            The same bank with ``skip`` set to the patches of that image.

        Raises:
            ValueError: for a bank that does not know the image of its patches.
        """
        if self.owners is None:
            raise ValueError("the bank does not know the image of its patches")
        return replace(self, skip=self.owners == owner)


def normalise(tokens: np.ndarray) -> np.ndarray:
    """Scale every row to unit length.

    Args:
        tokens: float ``(N, D)``.

    Returns:
        float32 ``(N, D)``; a zero row stays zero.
    """
    flat = tokens.astype(np.float32, copy=False)
    norms = np.linalg.norm(flat, axis=1, keepdims=True)
    result: np.ndarray = flat / np.maximum(norms, 1e-12)
    return result


def capacity(bank_size: int, dim: int) -> int:
    """Give how many patches the bank may hold: the cap, or less when the memory budget says so.

    Args:
        bank_size: the cap asked by the person.
        dim: the width of a token.

    Returns:
        At least 1.
    """
    return max(1, min(int(bank_size), BANK_BYTES // (2 * max(1, dim))))


def stratified_sample(labels: np.ndarray, room: int, seed: int) -> np.ndarray:
    """Choose which patches stay when there are more than ``room``.

    Water-filling: each label gets the same share of the room, a label with fewer patches keeps all of them
    and its unused part goes to the others.

    Args:
        labels: int ``(N,)``.
        room: how many patches may stay.
        seed: the seed of the draw.

    Returns:
        The sorted indices of the patches kept (all of them when ``N <= room``).
    """
    total = len(labels)
    if total <= room:
        return np.arange(total)
    found, counts = np.unique(labels, return_counts=True)
    quota = np.zeros(len(found), dtype=np.int64)
    open_labels = np.ones(len(found), dtype=bool)
    left = room
    while left > 0 and open_labels.any():
        share = max(1, left // int(open_labels.sum()))
        for position in np.flatnonzero(open_labels):
            take = min(share, int(counts[position] - quota[position]), left)
            quota[position] += take
            left -= take
            if quota[position] >= counts[position]:
                open_labels[position] = False
    generator = np.random.default_rng(seed)
    chosen = [
        generator.choice(np.flatnonzero(labels == label), size=int(size), replace=False)
        for label, size in zip(found, quota, strict=True)
        if size > 0
    ]
    result: np.ndarray = np.sort(np.concatenate(chosen))
    return result


def vote(
    tokens: np.ndarray,
    labels: np.ndarray,
    weights: np.ndarray,
    query: np.ndarray,
    k: int,
    skip: np.ndarray | None = None,
) -> np.ndarray:
    """Give the probability of each label of each query patch from its ``k`` nearest bank patches.

    Args:
        tokens: float ``(N, D)``, the bank, L2-normalised.
        labels: int ``(N,)``.
        weights: float32 ``(count,)``, the weight of the vote of each label.
        query: float ``(M, D)``, L2-normalised.
        k: how many neighbours vote (at most the patches that may vote).
        skip: bool ``(N,)``, the bank patches that do not vote, or None.

    Returns:
        float32 ``(M, count)``, each row summing to 1; all zeros when no bank patch may vote.
    """
    count = len(weights)
    out = np.zeros((len(query), count), dtype=np.float32)
    voters = len(tokens) - (0 if skip is None else int(skip.sum()))
    if voters <= 0:
        return out
    k = max(1, min(int(k), voters))
    bank = tokens.astype(np.float32, copy=False)
    step = max(1, CHUNK_BYTES // (4 * max(1, len(bank))))
    for start in range(0, len(query), step):
        sims = query[start : start + step].astype(np.float32, copy=False) @ bank.T
        if skip is not None:
            sims[:, skip] = -np.inf  # never among the k nearest: k is at most the patches that may vote
        if k < sims.shape[1]:
            near = np.argpartition(-sims, k - 1, axis=1)[:, :k]
        else:
            near = np.tile(np.arange(sims.shape[1]), (len(sims), 1))
        picked = np.take_along_axis(sims, near, axis=1)
        strength = np.exp((picked - picked.max(axis=1, keepdims=True)) / TEMPERATURE)
        strength = strength * weights[labels[near]]
        for label in range(count):
            out[start : start + len(sims), label] = (strength * (labels[near] == label)).sum(axis=1)
    total = out.sum(axis=1, keepdims=True)
    result: np.ndarray = out / np.maximum(total, 1e-12)
    return result


def calibrate(
    tokens: np.ndarray, labels: np.ndarray, owners: np.ndarray, count: int, k: int, weights: np.ndarray
) -> np.ndarray:
    """Choose the threshold of each class on the support, each fold voted by a bank built without it.

    Args:
        tokens: float ``(N, D)``, L2-normalised (the patches of the bank).
        labels: int ``(N,)``.
        owners: the image of each patch (fewer than two images: every threshold is 0.5).
        count: the number of labels.
        k: how many neighbours vote.
        weights: float32 ``(count,)``.

    Returns:
        float32 ``(count - 1,)``.
    """
    default = np.full(count - 1, _dense_head.DEFAULT_THRESHOLD, np.float32)
    images = np.unique(owners)
    if images.size < 2:
        return default
    fold_of_image = {int(image): index % FOLDS for index, image in enumerate(images)}
    folds = np.array([fold_of_image[int(image)] for image in owners])
    scored = np.zeros((len(tokens), count), np.float32)
    seen = np.zeros(len(tokens), bool)
    for fold in np.unique(folds):
        held = folds == fold
        if not (~held).any():
            continue
        scored[held] = vote(tokens[~held], labels[~held], weights, tokens[held], k)
        seen[held] = True
    if not seen.any():
        return default
    chosen: np.ndarray = _dense_head.choose_thresholds(scored[seen], labels[seen], count)
    return chosen


def build_bank(
    tokens: np.ndarray, labels: np.ndarray, owners: np.ndarray, count: int, k: int, bank_size: int, seed: int
) -> Bank:
    """Build the bank of a support: the stratified sample, then the thresholds on it by folds of images.

    Args:
        tokens: float32 ``(N, D)``, the labelled patches of the support.
        labels: int ``(N,)``.
        owners: the image of each patch.
        count: the number of labels (the background and the classes).
        k: how many neighbours vote.
        bank_size: the cap of the bank.
        seed: the seed of the sample.

    Returns:
        The bank, with the image of each of its patches.
    """
    sample = stratified_sample(labels, capacity(bank_size, tokens.shape[1]), seed)
    unit = normalise(tokens[sample])
    kept = labels[sample]
    weights = _dense_head.class_weights(labels, count).astype(np.float32)
    thresholds = calibrate(unit, kept, owners[sample], count, k, weights)
    return Bank(unit.astype(np.float16), kept, weights, thresholds, owners[sample].astype(np.int64))


def bank_probs(bank: Bank, tokens: np.ndarray, k: int) -> np.ndarray:
    """Give the probability of each class of each patch, remapped so its threshold falls at 0.5.

    Args:
        bank: the bank; its ``skip`` patches do not vote.
        tokens: float32 ``(M, D)``, not normalised.
        k: how many neighbours vote.

    Returns:
        float32 ``(M, C)``, the classes only (the background is left out), in 0 to 1.
    """
    probs = vote(bank.tokens, bank.labels, bank.weights, normalise(tokens), k, bank.skip)[:, 1:]
    result: np.ndarray = _dense_head.remap(probs, bank.thresholds)
    return result


def bank_arrays(bank: Bank) -> dict[str, np.ndarray]:
    """Give the arrays of a bank, to save in ``bank.npz``.

    Args:
        bank: the bank.

    Returns:
        ``tokens``, ``labels``, ``weights``, ``thresholds``.
    """
    return {
        "tokens": bank.tokens,
        "labels": bank.labels.astype(np.uint8),
        "weights": bank.weights,
        "thresholds": bank.thresholds,
    }


def bank_of(arrays: dict[str, np.ndarray]) -> Bank:
    """Rebuild a bank from the arrays of ``bank.npz``.

    Args:
        arrays: what ``bank_arrays`` gave.

    Returns:
        The bank.
    """
    return Bank(
        arrays["tokens"].astype(np.float16),
        arrays["labels"].astype(np.int64),
        arrays["weights"].astype(np.float32),
        arrays["thresholds"].astype(np.float32),
    )
