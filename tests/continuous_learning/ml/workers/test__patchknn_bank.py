import importlib
import sys
from pathlib import Path

import numpy as np

from continuous_learning.ml.core.runner import RUN_SCRIPT

# the module imports its neighbour ``_dense_head`` the way the workers do, from their own folder
sys.path.insert(0, str(Path(RUN_SCRIPT).parent))
bank = importlib.import_module("_patchknn_bank")


def two_clusters(per_class=20, seed=0):
    generator = np.random.default_rng(seed)
    centres = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float32)
    labels = np.repeat([0, 1], per_class)
    tokens = centres[labels] + 0.05 * generator.standard_normal((2 * per_class, 4)).astype(np.float32)
    owners = np.tile(np.arange(4), per_class // 2)
    return tokens, labels.astype(np.int64), owners.astype(np.int64)


def test_the_stratified_sample_keeps_small_labels_whole_and_is_deterministic():
    labels = np.array([0] * 90 + [1] * 5 + [2] * 5)
    first = bank.stratified_sample(labels, 30, 1)
    assert len(first) == 30 and (labels[first] == 1).sum() == 5 and (labels[first] == 2).sum() == 5
    assert np.array_equal(first, bank.stratified_sample(labels, 30, 1))
    assert not np.array_equal(first, bank.stratified_sample(labels, 30, 2))
    assert bank.stratified_sample(labels, 200, 1).tolist() == list(range(100))


def test_the_memory_budget_caps_the_bank(monkeypatch):
    assert bank.capacity(1000, 384) == 1000
    monkeypatch.setattr(bank, "BANK_BYTES", 2 * 384 * 10)
    assert bank.capacity(1000, 384) == 10 and bank.capacity(1000, 10**9) == 1


def test_the_vote_follows_the_nearest_patches_and_sums_to_one():
    tokens, labels, _ = two_clusters()
    unit = bank.normalise(tokens)
    probs = bank.vote(unit, labels, np.ones(2, np.float32), unit[[0, 39]], 5)
    assert np.allclose(probs.sum(axis=1), 1.0) and probs[0].argmax() == 0 and probs[1].argmax() == 1
    assert bank.vote(unit, labels, np.ones(2, np.float32), unit[:1], 1000).shape == (1, 2)


def test_chunks_give_the_same_vote(monkeypatch):
    tokens, labels, _ = two_clusters()
    unit = bank.normalise(tokens)
    whole = bank.vote(unit, labels, np.ones(2, np.float32), unit, 3)
    monkeypatch.setattr(bank, "CHUNK_BYTES", 4 * len(unit) * 3)
    assert np.allclose(whole, bank.vote(unit, labels, np.ones(2, np.float32), unit, 3))


def test_the_bank_round_trips_and_gives_class_probabilities_only():
    tokens, labels, owners = two_clusters()
    built = bank.build_bank(tokens, labels, owners, 2, 5, 1000, 0)
    again = bank.bank_of(bank.bank_arrays(built))
    probs = bank.bank_probs(again, tokens[[0, 39]], 5)
    assert probs.shape == (2, 1) and probs[0, 0] < 0.5 <= probs[1, 0]
    assert np.array_equal(probs, bank.bank_probs(built, tokens[[0, 39]], 5))


def test_a_single_image_keeps_the_default_thresholds():
    tokens, labels, _ = two_clusters()
    built = bank.build_bank(tokens, labels, np.zeros(len(labels), np.int64), 2, 5, 1000, 0)
    assert built.thresholds.tolist() == [0.5]


def test_the_cap_samples_the_bank_down():
    tokens, labels, owners = two_clusters()
    assert len(bank.build_bank(tokens, labels, owners, 2, 3, 10, 0).labels) == 10
