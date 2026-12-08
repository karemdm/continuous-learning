import numpy as np
import pytest

from continuous_learning.ml.embeddings import unknown


def blobs(sizes, dim=16, seed=0, spread=0.03):
    """Unit vectors in tight blobs, one per size; the ids say the blob."""
    rng = np.random.default_rng(seed)
    centres = rng.standard_normal((len(sizes), dim))
    rows, ids = [], []
    for blob, size in enumerate(sizes):
        for number in range(size):
            rows.append(centres[blob] + spread * rng.standard_normal(dim))
            ids.append(f"b{blob}-{number:03d}")
    vectors = np.array(rows, dtype=np.float32)
    return ids, vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def test_alike_images_form_one_cluster_each_and_the_biggest_comes_first():
    ids, vectors = blobs([14, 8, 6])
    clusters = unknown.cluster_unknown(ids, vectors)
    assert [len(cluster) for cluster in clusters] == [14, 8, 6]
    assert [{name.split("-")[0] for name in cluster} for cluster in clusters] == [{"b0"}, {"b1"}, {"b2"}]
    assert all(cluster == sorted(cluster) for cluster in clusters)


def test_images_in_no_cluster_of_the_minimum_size_are_not_listed():
    ids, vectors = blobs([12, 3, 1])
    clusters = unknown.cluster_unknown(ids, vectors)
    assert [len(cluster) for cluster in clusters] == [12]
    assert unknown.cluster_unknown(ids[:4], vectors[:4]) == []
    assert unknown.cluster_unknown([], np.zeros((0, 16), np.float32)) == []
    with pytest.raises(ValueError):
        unknown.cluster_unknown(ids, vectors[:3])


def test_the_threshold_is_the_lower_quartile_of_the_nearest_cosine_and_is_clamped():
    ids, vectors = blobs([10, 10])
    assert unknown.MIN_THRESHOLD <= unknown.cluster_threshold(vectors) <= unknown.MAX_THRESHOLD
    assert unknown.cluster_threshold(vectors[:1]) == unknown.MAX_THRESHOLD
    same = np.tile(vectors[:1], (6, 1))
    assert unknown.cluster_threshold(same) == unknown.MAX_THRESHOLD


def test_a_cluster_is_named_by_its_images_only():
    assert unknown.cluster_id(["b", "a"]) == unknown.cluster_id(["a", "b"])
    assert unknown.cluster_id(["a", "b"]) != unknown.cluster_id(["a", "c"])
    assert len(unknown.cluster_id(["a"])) == 10


def test_a_batch_with_many_more_dont_know_than_the_rest_looks_different():
    batches = ["new"] * 20 + ["old"] * 40
    flags = [True] * 12 + [False] * 8 + [True] * 4 + [False] * 36
    items = unknown.batch_shares(batches, flags)
    assert [item["batch"] for item in items] == ["old", "new"]
    old, new = items
    assert (new["images"], new["unknown"]) == (20, 12)
    assert new["share"] == pytest.approx(0.6) and new["others"] == pytest.approx(0.1)
    assert new["different"] is True and old["different"] is False  # old has fewer than the rest


def test_a_small_batch_or_a_single_batch_never_raises_the_alert():
    assert unknown.batch_shares(["a"] * 30, [True] * 30)[0]["different"] is False
    assert unknown.batch_shares(["a"] * 30, [True] * 30)[0]["others"] is None
    small = unknown.batch_shares(["a"] * 5 + ["b"] * 40, [True] * 5 + [False] * 40)
    assert [item["different"] for item in small] == [False, False]
    close = unknown.batch_shares(
        ["a"] * 20 + ["b"] * 20, [True] * 8 + [False] * 12 + [True] * 6 + [False] * 14
    )
    assert not any(item["different"] for item in close)
    with pytest.raises(ValueError):
        unknown.batch_shares(["a"], [])
