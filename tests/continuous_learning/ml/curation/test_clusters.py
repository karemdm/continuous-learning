import numpy as np

from continuous_learning.ml.curation.clusters import cluster, kmeans, silhouette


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


def test_the_number_of_clusters_follows_the_data_and_the_biggest_comes_first():
    x, truth = blobs(per=20, centres=((0, 0), (10, 0), (0, 10), (10, 10), (20, 20), (-10, 10)))
    labels = cluster(x)
    assert len(set(labels.tolist())) == 6
    assert np.array_equal(cluster(x), labels)  # deterministic
    sizes = np.bincount(labels)
    assert (np.diff(sizes) <= 0).all()


def test_too_few_points_are_one_cluster():
    assert cluster(np.random.default_rng(0).normal(size=(5, 3))).tolist() == [0] * 5
