import numpy as np

from continuous_learning.ml.curation.clusters import (
    biggest_first,
    cluster,
    join_noise,
    kmeans,
    means_by_cluster,
    silhouette,
)


def blobs(per=15, centres=((0, 0), (10, 0), (0, 10), (10, 10)), seed=0):
    rng = np.random.default_rng(seed)
    x = np.vstack([np.array(c) + rng.normal(0, 0.3, (per, 2)) for c in centres])
    truth = np.repeat(np.arange(len(centres)), per)
    return x, truth


def test_kmeans_recovers_separated_blobs_and_the_silhouette_is_high():
    x, truth = blobs()
    assigned = kmeans(x, 4)
    pairs = {(int(a), int(b)) for a, b in zip(truth, assigned, strict=True)}
    assert len(pairs) == 4  # each blob is one cluster
    assert silhouette(x, assigned) > 0.8
    assert silhouette(x, np.zeros(len(x), dtype=np.int64)) == 0.0


def test_kmeans_finds_the_same_ten_groups_whatever_the_seed():
    rng = np.random.default_rng(1)
    centres = rng.normal(size=(10, 20)) * 3
    x = np.concatenate([centre + rng.normal(size=(20, 20)) * 0.5 for centre in centres])
    truth = np.repeat(np.arange(10), 20)
    for seed in range(6):  # one start mixes two groups for seeds 0, 3 and 5
        assigned = kmeans(x, 10, seed)
        assert all(len(np.unique(truth[assigned == number])) == 1 for number in range(10))


def test_the_number_of_clusters_follows_the_data_and_the_biggest_comes_first():
    x, truth = blobs(per=20, centres=((0, 0), (10, 0), (0, 10), (10, 10), (20, 20), (-10, 10)))
    labels = cluster(x)
    assert len(set(labels.tolist())) == 6
    assert np.array_equal(cluster(x), labels)  # deterministic
    sizes = np.bincount(labels)
    assert (np.diff(sizes) <= 0).all()


def test_a_set_bigger_than_the_sample_chooses_k_on_the_sample_and_still_groups_every_point():
    x, truth = blobs(per=400)  # 1,600 points, more than the sample of the silhouette
    labels = cluster(x)
    assert len(labels) == len(x)
    pairs = {(int(a), int(b)) for a, b in zip(truth, labels, strict=True)}
    assert len(pairs) == 4  # each blob is one cluster
    assert np.array_equal(cluster(x), labels)


def test_too_few_points_are_one_cluster():
    assert cluster(np.random.default_rng(0).normal(size=(5, 3))).tolist() == [0] * 5


def test_a_chosen_k_gives_that_many_clusters_within_half_the_points():
    x, _ = blobs()
    assert len(set(cluster(x, 7).tolist())) == 7
    assert np.array_equal(cluster(x, 7), cluster(x, 7))  # seeded
    assert len(set(cluster(x[:8], 30).tolist())) <= 4


def test_noise_joins_the_nearest_cluster_and_the_biggest_comes_first():
    x = np.array([[0.0, 0], [0.1, 0], [0.2, 0], [10, 0], [10.1, 0], [9.0, 0], [0.5, 0]])
    labels = np.array([4, 4, 4, 7, 7, -1, -1])
    assert join_noise(x, labels).tolist() == [0, 0, 0, 1, 1, 1, 0]
    assert join_noise(x, np.full(7, -1)).tolist() == [0] * 7
    assert biggest_first(np.array([1, 1, 0, 2, 2, 2])).tolist() == [1, 1, 2, 0, 0, 0]


def test_the_centres_move_to_the_mean_of_their_points_and_an_empty_cluster_stays():
    x = np.random.default_rng(2).normal(size=(40, 3))
    assigned = np.array([0, 2, 3] * 13 + [3])  # no point in cluster 1
    middle = np.full((4, 3), 7.0)
    means_by_cluster(x, assigned, middle)
    for number in (0, 2, 3):
        assert np.allclose(middle[number], x[assigned == number].mean(axis=0), rtol=0, atol=1e-12)
    assert (middle[1] == 7.0).all()
