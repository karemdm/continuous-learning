"""The per-position Gaussian of the PaDiM worker (``ano-padim``), NumPy only.

PaDiM models the features of the Normal images at each position of the patch grid as one multivariate Gaussian
(a mean and a covariance per position) and scores a patch of a new image by its Mahalanobis distance to the
Gaussian of its position. The fit is closed form, so it is kept as sums that can be added and subtracted:

- ``Moments``: for each position, the number of images, the sum of the features and the sum of their outer
  products. Two ``Moments`` add; subtracting the moments of some images leaves the Gaussian of the others (the
  leave-one-out of the worker).
- ``gaussian``: the mean and the inverse covariance of a ``Moments``, with ``EPSILON`` on the diagonal (the
  regularisation of the paper, which also keeps the covariance of one or a few images invertible). The
  inverse is one small LAPACK call per position; the worker passes its own ``invert`` (``padim.py``),
  because a BLAS that spreads each of these calls over many threads is about 100 times slower than one
  thread.
- ``mahalanobis``: the distance of the features of one image to those Gaussians.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

EPSILON = 0.01  # added to the diagonal of every covariance


@dataclass(frozen=True)
class Moments:
    """The sums a Gaussian per position is made of.

    Attributes:
        count: how many images.
        total: float64 ``(P, D)``, the sum of the features of the images at each position.
        outer: float64 ``(P, D, D)``, the sum of their outer products.
    """

    count: int
    total: np.ndarray
    outer: np.ndarray

    def __add__(self, other: "Moments") -> "Moments":
        """Add the moments of other images.

        Args:
            other: the moments to add.

        Returns:
            The moments of both sets of images.
        """
        return Moments(self.count + other.count, self.total + other.total, self.outer + other.outer)

    def __sub__(self, other: "Moments") -> "Moments":
        """Take the moments of some of the images away.

        Args:
            other: the moments of images that were added.

        Returns:
            The moments of the others.
        """
        return Moments(self.count - other.count, self.total - other.total, self.outer - other.outer)


def empty(positions: int, dim: int) -> Moments:
    """Give the moments of no image.

    Args:
        positions: the positions of the grid.
        dim: the features per position.

    Returns:
        Zero moments.
    """
    return Moments(0, np.zeros((positions, dim)), np.zeros((positions, dim, dim)))


def moments(features: np.ndarray) -> Moments:
    """Give the moments of one image.

    Args:
        features: float32 ``(P, D)``, the features of the image at each position.

    Returns:
        The moments of one image.
    """
    values = features.astype(np.float64)
    return Moments(1, values, np.einsum("pd,pe->pde", values, values))


def gaussian(
    sums: Moments, invert: Callable[[np.ndarray], np.ndarray] = np.linalg.inv
) -> tuple[np.ndarray, np.ndarray]:
    """Give the mean and the inverse covariance at each position.

    Args:
        sums: the moments of the images (at least one).
        invert: inverts a float64 ``(P, D, D)`` stack of matrices.

    Returns:
        float32 ``(P, D)`` and float32 ``(P, D, D)``.

    Raises:
        ValueError: if the moments hold no image.
    """
    if sums.count < 1:
        raise ValueError("a Gaussian needs at least one image")
    mean = sums.total / sums.count
    covariance = sums.outer / sums.count - np.einsum("pd,pe->pde", mean, mean)
    covariance *= sums.count / max(1, sums.count - 1)  # the unbiased estimate; one image gives zero
    covariance += EPSILON * np.eye(covariance.shape[1])
    return mean.astype(np.float32), invert(covariance).astype(np.float32)


def mahalanobis(features: np.ndarray, mean: np.ndarray, inverse: np.ndarray) -> np.ndarray:
    """Give the Mahalanobis distance of the features of one image at each position.

    Args:
        features: float32 ``(P, D)``.
        mean: float32 ``(P, D)``.
        inverse: float32 ``(P, D, D)``.

    Returns:
        float32 ``(P,)``.
    """
    delta = features.astype(np.float32) - mean
    squared = np.einsum("pd,pde,pe->p", delta, inverse, delta)
    result: np.ndarray = np.sqrt(np.clip(squared, 0.0, None)).astype(np.float32)
    return result
