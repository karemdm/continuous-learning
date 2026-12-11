"""The map worker: UMAP of the stored embeddings, in the ML Python (the only place ``umap-learn`` lives).

The server writes the reduced embeddings (PCA to 50 dimensions) to ``spec["inputs"]["vectors"]``, a ``.npy``
file; this worker runs UMAP on them (cosine metric, a fixed seed, ``n_neighbors`` and ``min_dist`` from the
params) and writes the 2D coordinates to ``spec["inputs"]["coords"]``. Without ``umap-learn`` the module
does not load (an ``ImportError``), the worker ends with an error and the server keeps the PCA layout and
says so. Standard library, NumPy and ``umap`` only.
"""

from pathlib import Path
from typing import Any

import numpy as np
import umap

PHASE = "umap"


class Family:
    """The UMAP worker.

    Args:
        spec: the content of ``spec.json``.
    """

    def __init__(self, spec: dict[str, Any]) -> None:
        params: dict[str, Any] = spec.get("params") or {}
        inputs: dict[str, Any] = spec.get("inputs") or {}
        self.vectors = Path(str(inputs["vectors"]))
        self.coords = Path(str(inputs["coords"]))
        self.neighbours = int(params.get("n_neighbors", 15))
        self.min_dist = float(params.get("min_dist", 0.1))
        self.seed = int(spec.get("seed") or 0)

    def project(self, session: Any) -> dict[str, Any]:
        """Run UMAP and write the coordinates.

        Args:
            session: the protocol session.

        Returns:
            ``{"method": "umap", "count": n}``.
        """
        data = np.load(self.vectors, allow_pickle=False).astype(np.float32)
        session.progress(PHASE, 0, 1)
        count = len(data)
        neighbours = max(2, min(self.neighbours, count - 1))
        reducer = umap.UMAP(
            n_components=2,
            n_neighbors=neighbours,
            min_dist=self.min_dist,
            metric="cosine",
            random_state=self.seed,
        )
        xy = np.asarray(reducer.fit_transform(data), dtype=np.float32)
        np.save(self.coords, xy, allow_pickle=False)
        session.progress(PHASE, 1, 1)
        return {"method": "umap", "count": count}
