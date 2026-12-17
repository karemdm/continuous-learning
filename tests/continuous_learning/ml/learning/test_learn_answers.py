import numpy as np

from continuous_learning.ml.embeddings.head_fit import fit
from continuous_learning.ml.embeddings.ranking import AT_RANDOM, BLOCK, VARIETY, draws_of
from continuous_learning.ml.learning.learn_answers import support_fingerprint, useful_order


def test_the_order_draws_the_last_images_of_each_block_at_random_by_their_id():
    rng = np.random.default_rng(5)
    rows = rng.standard_normal((52, 16)).astype(np.float32)
    rows /= np.linalg.norm(rows, axis=1, keepdims=True)
    support, targets = rows[:12], rows[12:]
    model = fit(support, ["a", "b", "c"] * 4)
    ids = [f"{index:016x}" for index in range(40)]
    order = useful_order(ids, targets, support, model.predict(targets), {}, {}, 3)
    block = [image for image, _ in order[:BLOCK]]
    useful = block[: BLOCK - AT_RANDOM]
    draws = dict(zip(ids, draws_of(ids).tolist(), strict=True))
    assert block[BLOCK - AT_RANDOM :] == sorted(set(ids) - set(useful), key=draws.__getitem__)[:AT_RANDOM]
    assert [reason for _, reason in order[BLOCK - AT_RANDOM : BLOCK]] == [VARIETY] * AT_RANDOM


def test_the_excluded_images_are_part_of_the_support_fingerprint_and_none_changes_nothing():
    plain = support_fingerprint("x", {"a": "c1"})
    assert support_fingerprint("x", {"a": "c1"}, []) == plain
    with_exclusion = support_fingerprint("x", {"a": "c1"}, ["z"])
    assert with_exclusion != plain
    assert support_fingerprint("x", {"a": "c1"}, ["z", "z"]) == with_exclusion
    assert support_fingerprint("x", {"a": "c1"}, ["y", "z"]) != with_exclusion
