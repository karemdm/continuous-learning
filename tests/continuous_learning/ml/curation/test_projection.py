import numpy as np

from continuous_learning.ml.curation.projection import layout_2d, pca


def test_pca_keeps_the_axis_of_most_variance_first_and_is_deterministic():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, (40, 5)) * np.array([5.0, 1.0, 0.5, 0.2, 0.1])
    first, second = pca(x, 3), pca(x, 3)
    assert first.shape == (40, 3) and first.dtype == np.float32 and np.array_equal(first, second)
    assert first[:, 0].std() > first[:, 1].std() > first[:, 2].std()
    assert abs(first.mean(axis=0)).max() < 1e-4


def test_few_images_or_dimensions_still_give_two_columns():
    assert pca(np.zeros((0, 4))).shape == (0, 2)
    assert pca(np.array([[1.0, 2.0, 3.0]])).shape == (1, 2)
    assert pca(np.random.default_rng(1).normal(size=(10, 1))).shape == (10, 2)


def test_the_layout_fits_the_box():
    xy = layout_2d(pca(np.random.default_rng(2).normal(size=(30, 8))))
    assert xy.shape == (30, 2) and np.abs(xy).max() == 1.0
    assert layout_2d(np.zeros((3, 2), dtype=np.float32)).tolist() == np.zeros((3, 2)).tolist()


def test_pca_gives_the_components_of_an_svd_of_the_data():
    x = np.random.default_rng(3).normal(size=(200, 12)) * np.linspace(3.0, 0.2, 12)
    centred = x - x.mean(axis=0)
    _, singular, rows = np.linalg.svd(centred, full_matrices=False)
    signs = np.sign(rows[np.arange(4), np.abs(rows[:4]).argmax(axis=1)])
    expected = centred @ (rows[:4] * signs[:, None]).T
    found = pca(x, 4)
    assert np.allclose(found, expected, atol=1e-4)
    assert np.allclose(found.std(axis=0) * np.sqrt(len(x)), singular[:4], rtol=1e-4)
