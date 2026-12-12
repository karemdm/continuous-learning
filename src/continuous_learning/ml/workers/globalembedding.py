"""The worker of the anomaly family ``ano-embedding``: ``fit``, ``predict``, ``self_check`` (torch + timm).

The whole image is one vector: the class token of the backbone (DINOv3), L2-normalised. A Normal image goes
into the bank as one row, and an image is scored by its cosine distance to the nearest row of the bank (the
``k`` nearest when ``k`` is more than 1). Nothing is trained. Unlike the patch families (``anomalydino.py``,
``musc.py``) it sees the layout of the whole image, so it can tell a shifted, tilted or missing part, which no
single patch shows, from a normal image.

It builds on the AnomalyDINO worker: the same spec, files and protocol, the same leave-one-out scores of the
Normal images (``out/normal_scores.npy``), with a patch grid of 1 x 1: the map of an image is its score, and
the foreground mask is never used. ``out/vectors.npy`` is the same embedding the score comes from.
"""

from typing import Any

import _anomaly
import numpy as np
import torch
from anomalydino import Family as PatchKnnFamily


class Family(PatchKnnFamily):  # type: ignore[misc]
    """The global-embedding worker.

    Args:
        spec: the content of ``spec.json``.
    """

    CHECK_SIZE = 64  # four patches of 16 a side

    def __init__(self, spec: dict[str, Any]) -> None:
        super().__init__(spec)
        self.mask_setting = _anomaly.MASK_OFF

    def encode(self, batch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Give the L2-normalised class token of the last block (after its norm), as the only token.

        Args:
            batch: float32 ``(B, 3, size, size)``.

        Returns:
            float32 ``(B, 1, dim)`` and float32 ``(B, dim)``: the same embedding, as the one patch and as the
            global embedding of each image.
        """
        with torch.inference_mode():
            features = self.model.forward_features(torch.from_numpy(batch).to(self.device))
            whole = torch.nn.functional.normalize(features[:, 0, :].float(), dim=1)
        vectors: np.ndarray = np.ascontiguousarray(whole.cpu().numpy(), dtype=np.float32)
        return vectors[:, None, :], vectors

    def grid(self) -> tuple[int, int]:
        """Give the grid of the map: one cell.

        Returns:
            ``(1, 1)``.
        """
        return 1, 1

    def mask_shares(self, tokens: list[np.ndarray], shape: tuple[int, int]) -> list[tuple[float, float]]:
        """Say that there is no foreground mask to decide on.

        Args:
            tokens: the embedding of each Normal image (unused).
            shape: the grid (unused).

        Returns:
            An empty list.
        """
        return []
