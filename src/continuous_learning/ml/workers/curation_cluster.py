"""The cluster worker: HDBSCAN or agglomerative (Ward) clusters of the stored embeddings, in the ML Python.

The server writes the reduced embeddings (PCA to 50 dimensions) to ``spec["inputs"]["vectors"]``, a ``.npy``
file; this worker clusters them with scikit-learn and writes the label of each point to
``spec["inputs"]["labels"]`` (-1 marks a point HDBSCAN leaves as noise; the server gives it the nearest
cluster). ``params["method"]`` is ``hdbscan`` (``min_cluster_size`` from the params) or ``ward`` (``k``
clusters). Both are deterministic. Without scikit-learn the module does not load (an ``ImportError``), the
worker ends with an error and the server keeps k-means and says so. Standard library, NumPy and ``sklearn``
only.
"""

from pathlib import Path
from typing import Any

import numpy as np
from sklearn.cluster import HDBSCAN, AgglomerativeClustering

PHASE = "cluster"


class Family:
    """The cluster worker.

    Args:
        spec: the content of ``spec.json``.
    """

    def __init__(self, spec: dict[str, Any]) -> None:
        params: dict[str, Any] = spec.get("params") or {}
        inputs: dict[str, Any] = spec.get("inputs") or {}
        self.vectors = Path(str(inputs["vectors"]))
        self.labels = Path(str(inputs["labels"]))
        self.method = str(params.get("method", "hdbscan"))
        self.k = int(params.get("k") or 8)  # a method without k (HDBSCAN) sends None
        self.min_size = int(params.get("min_cluster_size", 5))

    def cluster(self, session: Any) -> dict[str, Any]:
        """Cluster the points and write their labels.

        Args:
            session: the protocol session.

        Returns:
            ``{"method": <method>, "count": n}``.
        """
        data = np.load(self.vectors, allow_pickle=False).astype(np.float64)
        session.progress(PHASE, 0, 1)
        count = len(data)
        if self.method == "ward":
            model: Any = AgglomerativeClustering(n_clusters=max(2, min(self.k, count // 2)), linkage="ward")
        else:
            model = HDBSCAN(min_cluster_size=max(2, min(self.min_size, count)))
        labels = np.asarray(model.fit_predict(data), dtype=np.int64)
        np.save(self.labels, labels, allow_pickle=False)
        session.progress(PHASE, 1, 1)
        return {"method": self.method, "count": count}
