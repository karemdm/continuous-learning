import numpy as np

from continuous_learning.ml.curation import label_check
from continuous_learning.ml.curation.label_check import (
    check_labels,
    folds_of,
    groups_per_class,
    head_probabilities,
    neighbour_probabilities,
)
from continuous_learning.ml.embeddings.heads import knn_scores, unit_rows


def two_clusters(per_class=8, seed=0):
    """Class A around one direction, class B around another; each image is its own group."""
    rng = np.random.default_rng(seed)
    a = np.array([1.0, 0, 0, 0]) + rng.normal(0, 0.05, (per_class, 4))
    b = np.array([0, 1.0, 0, 0]) + rng.normal(0, 0.05, (per_class, 4))
    vectors = np.vstack([a, b]).astype(np.float32)
    ids = [f"a{n}" for n in range(per_class)] + [f"b{n}" for n in range(per_class)]
    labels = ["A"] * per_class + ["B"] * per_class
    return ids, vectors, labels, list(ids)


def test_a_wrongly_labelled_image_is_the_one_found():
    ids, vectors, labels, groups = two_clusters()
    labels[0] = "B"  # a0 looks like class A but is labelled B
    found = check_labels(ids, vectors, labels, groups)
    assert found.enough and found.checked == len(ids)
    assert [item.image_id for item in found.suspects] == ["a0"]
    suspect = found.suspects[0]
    assert (suspect.label, suspect.suggested) == ("B", "A") and label_check.MIN_LEAD <= suspect.score <= 1
    assert suspect.score <= suspect.share <= 1  # the given class has share - score
    assert suspect.neighbours and all(name == "A" for _, name, _ in suspect.neighbours)


def test_a_lead_under_the_margin_is_a_doubt_not_a_mislabel(monkeypatch):
    ids, vectors, labels, groups = two_clusters()
    labels[0] = "B"
    lead = check_labels(ids, vectors, labels, groups).suspects[0].score
    monkeypatch.setattr(label_check, "MIN_LEAD", lead + 0.01)
    assert check_labels(ids, vectors, labels, groups).suspects == ()


def test_clean_labels_have_no_suspects():
    ids, vectors, labels, groups = two_clusters()
    found = check_labels(ids, vectors, labels, groups)
    assert found.enough and found.suspects == ()


def test_a_copy_does_not_vouch_for_its_twin():
    ids, vectors, labels, groups = two_clusters(per_class=6)
    labels[0] = "B"
    vectors[1] = vectors[0]  # a1 is a copy of the mislabelled a0, and says A
    groups[1] = groups[0]
    labels[1] = "B"  # the copy carries the same wrong label
    found = check_labels(ids, vectors, labels, groups)
    assert {item.image_id for item in found.suspects} >= {"a0", "a1"}
    assert all(other not in {"a0", "a1"} for item in found.suspects for other, _, _ in item.neighbours)


def test_too_few_classes_or_groups_is_not_enough():
    ids, vectors, labels, groups = two_clusters(per_class=2)
    assert check_labels(ids, vectors, labels, groups).enough is False
    one_class = check_labels(ids, vectors, ["A"] * len(ids), groups)
    assert one_class.enough is False and one_class.suspects == ()


def test_groups_per_class_and_folds_keep_a_group_together():
    assert groups_per_class(["A", "A", "B"], ["g1", "g1", "g2"]) == {"A": 1, "B": 1}
    groups = ["x", "x", "y", "z", "z", "w"]
    fold = folds_of(groups, 3)
    assert fold[0] == fold[1] and fold[3] == fold[4]


def test_the_head_gives_shares_that_sum_to_one():
    ids, vectors, labels, groups = two_clusters()
    y = np.array([0] * 8 + [1] * 8)
    shares = head_probabilities(vectors.astype(np.float64), y, 2, groups)
    assert shares.shape == (16, 2) and np.allclose(shares.sum(axis=1), 1.0)
    assert (shares.argmax(axis=1) == y).mean() > 0.9


def test_the_vote_in_blocks_matches_the_vote_over_every_pair(monkeypatch):
    rng = np.random.default_rng(3)
    x = unit_rows(rng.normal(size=(23, 6)))
    y = rng.integers(0, 3, 23)
    groups = [f"g{n // 2}" for n in range(23)]  # pairs: a twin never votes
    monkeypatch.setattr(label_check, "BLOCK", 4)
    steps = []
    votes, has_neighbour, nearest, sims = neighbour_probabilities(
        x, y, 3, groups, lambda done, total: steps.append((done, total))
    )
    assert steps == [(4, 23), (8, 23), (12, 23), (16, 23), (20, 23), (23, 23)]  # after each block
    full = x @ x.T
    full[np.array(groups)[:, None] == np.array(groups)[None, :]] = -np.inf
    assert np.allclose(votes, knn_scores(full, y, 3, label_check.K)) and has_neighbour.all()
    expected = np.argsort(-full, axis=1, kind="stable")[:, : label_check.K]
    assert (nearest == expected).all() and np.allclose(sims, np.take_along_axis(full, expected, axis=1))
