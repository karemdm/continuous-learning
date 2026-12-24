"""The layout of the similarity map: a deterministic PCA in NumPy (no new dependency).

``pca`` reduces the stored embeddings to ``PCA_DIMS`` dimensions: the input of the UMAP worker, of the
clusters and, in two dimensions, the instant layout shown while UMAP is not installed or has not run. The sign
of each component is fixed (its largest entry is positive), so the same images always give the same picture.
"""

import numpy as np

PCA_DIMS = 50
MIN_COLUMNS = 2


def pca(vectors: np.ndarray, dims: int = PCA_DIMS) -> np.ndarray:
    """Project vectors on their first principal components.

    Args:
        vectors: ``(n, dim)`` embeddings.
        dims: how many components to keep at most.

    Returns:
        float32 ``(n, k)`` with ``k = min(dims, n, dim)`` and at least two columns (zeros when there is not
        enough variation), centred on the mean.
    """
    data = np.asarray(vectors, dtype=np.float64)
    count = len(data)
    if count == 0:
        return np.zeros((0, MIN_COLUMNS), dtype=np.float32)
    centred = data - data.mean(axis=0)
    # the axes of the covariance (dim x dim) are those of an SVD of the data, much faster for many images
    values, axes = np.linalg.eigh(centred.T @ centred)
    keep = max(1, min(dims, count, len(values)))
    components = axes[:, np.argsort(values, kind="stable")[::-1][:keep]].T.copy()
    for index in range(keep):
        if components[index, np.abs(components[index]).argmax()] < 0:
            components[index] *= -1.0
    projected = centred @ components.T
    if projected.shape[1] < MIN_COLUMNS:
        projected = np.hstack([projected, np.zeros((count, MIN_COLUMNS - projected.shape[1]))])
    return np.asarray(projected, dtype=np.float32)


def layout_2d(projected: np.ndarray) -> np.ndarray:
    """Take the first two principal components as a layout, scaled to the box -1 to 1.

    Args:
        projected: the output of ``pca``.

    Returns:
        float32 ``(n, 2)``.
    """
    xy = np.asarray(projected[:, :2], dtype=np.float64)
    scale = float(np.abs(xy).max()) if xy.size else 0.0
    return np.asarray(xy / scale if scale > 0 else xy, dtype=np.float32)
