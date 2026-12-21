import numpy as np

from continuous_learning.labeling.classes.label_index import LabelEntry
from continuous_learning.ml.embeddings.head_fit import fit
from continuous_learning.ml.embeddings.ranking import AT_RANDOM, BLOCK, VARIETY, draws_of
from continuous_learning.ml.learning.learn_answers import measure_model, support_fingerprint, useful_order
from continuous_learning.ml.measure.measure import NOT_ENOUGH_DATA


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


def test_a_class_of_the_model_with_no_image_kept_to_measure_is_in_its_measure():
    rng = np.random.default_rng(2)
    rows = rng.standard_normal((40, 8)).astype(np.float32)
    rows /= np.linalg.norm(rows, axis=1, keepdims=True)
    model = fit(rows[:9], ["a", "b", "c"] * 3)
    ids = [f"r{index}" for index in range(31)]
    entries = {
        image_id: LabelEntry(image_id, 0, None, None, reference="ab"[n % 2]) for n, image_id in enumerate(ids)
    }
    found = measure_model(model, model.predict(rows[9:]), ids, entries, {}, len(ids), [])
    assert found["status"] == NOT_ENOUGH_DATA
    assert [(row["class"], row["n"]) for row in found["classes"]] == [("a", 16), ("b", 15), ("c", 0)]
