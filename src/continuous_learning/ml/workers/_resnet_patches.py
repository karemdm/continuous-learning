"""What the PaDiM and PatchCore workers share: a ResNet of ``timm`` cut into feature layers on a grid of 8.

``ResNetFamily`` builds on the ``Family`` of ``anomalydino.py`` (the spec, the files and the protocol) and
gives the network, the patch grid and the width of the global embedding; each worker joins the layers its own
way in ``encode``.
"""

import time
from pathlib import Path
from typing import Any

import numpy as np
import timm
import torch
from anomalydino import Family as PatchKnnFamily

STRIDE = 8  # the stride of the joined features: the patch grid is the input over 8


class ResNetFamily(PatchKnnFamily):  # type: ignore[misc]
    """An anomaly worker on the feature layers ``OUT_INDICES`` of a ResNet.

    Args:
        spec: the content of ``spec.json``.
    """

    OUT_INDICES: tuple[int, ...] = ()

    def load(self) -> float:
        """Build the network, cut after the last layer of ``OUT_INDICES``, on the device.

        Returns:
            The seconds it took.

        Raises:
            FileNotFoundError: if the weights file is missing.
        """
        started = time.perf_counter()
        if self.device == "cpu" and self.threads > 0:
            torch.set_num_threads(self.threads)
        torch.manual_seed(self.seed)
        options: dict[str, Any] = {"features_only": True, "out_indices": self.OUT_INDICES}
        if self.random_weights:
            options["pretrained"] = False
        else:
            if not self.weights or not Path(str(self.weights)).is_file():
                raise FileNotFoundError(f"weights file not found: {self.weights}")
            options["pretrained"] = True
            options["pretrained_cfg_overlay"] = {"file": str(self.weights)}
        model: Any = timm.create_model(self.model_name, **options)
        self.model = model.eval().to(self.device)
        return time.perf_counter() - started

    def channels(self) -> int:
        """Give the channels of the layers together.

        Returns:
            The width of the joined features, which is also the width of the global embedding.
        """
        return int(sum(self.model.feature_info.channels()))

    def grid(self) -> tuple[int, int]:
        """Give the patch grid of the input size.

        Returns:
            ``(h, w)`` in patches.
        """
        return self.size // STRIDE, self.size // STRIDE

    def stack_vectors(self, vectors: list[np.ndarray]) -> np.ndarray:
        """Stack the global embeddings in a float16 matrix, empty but with the right width when none.

        Args:
            vectors: the embedding of each image read, float32 ``(dim,)``.

        Returns:
            float16 ``(len(vectors), dim)``.
        """
        if not vectors:
            return np.zeros((0, self.channels()), dtype=np.float16)
        return np.asarray(np.stack(vectors), dtype=np.float16)
