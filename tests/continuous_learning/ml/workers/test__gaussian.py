"""The per-position Gaussian of the PaDiM worker: moments, inverse covariance, distance."""

import numpy as np
import pytest

from continuous_learning.ml.workers import _gaussian


def features(seed, positions=3, dim=2):
    return np.random.default_rng(seed).standard_normal((positions, dim)).astype(np.float32)


def test_moments_add_and_subtract_to_those_of_the_other_images():
    first, second, third = (_gaussian.moments(features(seed)) for seed in range(3))
    both = first + second
    assert both.count == 2 and np.allclose(both.total, first.total + second.total)
    left = (both + third) - third
    assert left.count == 2 and np.allclose(left.outer, both.outer)


def test_the_gaussian_is_the_mean_and_the_inverse_of_the_regularised_covariance():
    data = np.random.default_rng(0).standard_normal((50, 1, 3)).astype(np.float32)
    sums = _gaussian.empty(1, 3)
    for item in data:
        sums = sums + _gaussian.moments(item)
    mean, inverse = _gaussian.gaussian(sums)
    assert mean.shape == (1, 3) and inverse.shape == (1, 3, 3)
    assert np.allclose(mean[0], data[:, 0].mean(axis=0), atol=1e-5)
    covariance = np.cov(data[:, 0].astype(np.float64).T) + _gaussian.EPSILON * np.eye(3)
    assert np.allclose(inverse[0], np.linalg.inv(covariance), atol=1e-3)


def test_the_inverse_is_the_one_the_worker_passes():
    asked = []
    sums = _gaussian.moments(features(0)) + _gaussian.moments(features(1))

    def invert(matrices):
        asked.append(matrices.shape)
        return np.linalg.inv(matrices)

    assert np.allclose(_gaussian.gaussian(sums, invert)[1], _gaussian.gaussian(sums)[1])
    assert asked == [(3, 2, 2)]


def test_one_image_gives_a_covariance_of_epsilon_and_no_image_is_refused():
    one = _gaussian.moments(features(0))
    mean, inverse = _gaussian.gaussian(one)
    assert np.allclose(inverse[0], np.eye(2) / _gaussian.EPSILON, rtol=1e-4)
    with pytest.raises(ValueError):
        _gaussian.gaussian(_gaussian.empty(3, 2))


def test_the_distance_is_zero_on_the_mean_and_grows_with_the_gap():
    sums = _gaussian.empty(2, 2)
    for seed in range(20):
        sums = sums + _gaussian.moments(features(seed, positions=2))
    mean, inverse = _gaussian.gaussian(sums)
    assert np.allclose(_gaussian.mahalanobis(mean, mean, inverse), 0.0)
    near = _gaussian.mahalanobis(mean + 0.5, mean, inverse)
    far = _gaussian.mahalanobis(mean + 5.0, mean, inverse)
    assert (far > near).all() and near.dtype == np.float32
