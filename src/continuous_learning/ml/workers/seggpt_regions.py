"""The worker of ``sem-matching-seggpt``: regions in context with SegGPT (torch + transformers).

Nothing is trained and no head is fitted: the support images with their masks are the prompt. The choice of
the prompts, the leave-one-out scores of the support and the files are those of ``_example_regions.Family``;
this module gives the network. Every class costs one pass of the network per shot and image: the network
paints one binary mask per pass, and the probability of the class is how white it painted each pixel
(``_seggpt.py``).

Spec (written by the server): ``component.dino`` (``weights``: the checkpoint the server downloaded and
verified), ``params`` (``shots``, ``ensemble``), ``inputs.classes``, ``inputs.dataset`` (``fit``: the dataset
view, masks as PNG paths, polygons also read), ``inputs.validation`` and ``inputs.predict``
(``[{id, path}]``), ``inputs.weights`` (``predict``: the ``prompts.npz`` of a ``fit``), ``device``,
``threads``, ``seed``, ``out_dir``. ``spec["test"]["random_weights"]`` (tests only) builds a tiny network.

The probabilities are written on a grid of ``GRID`` x ``GRID`` cells, which the core stretches to the image.
"""

from pathlib import Path
from typing import Any

import _example_regions
import _seggpt
import numpy as np
import torch
from _example_regions import Prompts
from PIL import Image

GRID = _seggpt.SIDE // 2  # the cells a side of the probability file
FEATURE = "feature"


class Family(_example_regions.Family):  # type: ignore[misc]  # a neighbour module, not on the path of mypy
    """The ``sem-matching-seggpt`` worker.

    Args:
        spec: the content of ``spec.json``.
    """

    SIDE = _seggpt.SIDE
    GRID = GRID
    RESAMPLE = Image.Resampling.BICUBIC
    COMPONENT = "dino"

    def __init__(self, spec: dict[str, Any]) -> None:
        super().__init__(spec)
        self.feature_ensemble = str(self.params.get("ensemble", FEATURE)) == FEATURE

    def load(self) -> None:
        """Build the network on the device.

        Raises:
            FileNotFoundError: if the weights file is missing.
        """
        if self.device == "cpu" and self.threads > 0:
            torch.set_num_threads(self.threads)
        torch.manual_seed(self.seed)
        weights = Path(str(self.weights)) if self.weights else None
        self.model = _seggpt.build_model(weights, self.random_weights, self.device)

    def class_planes(self, query: np.ndarray, prompts: Prompts, planes: np.ndarray) -> None:
        """Paint the probability of each class with a prompt on one image.

        Args:
            query: the image, uint8 ``(SIDE, SIDE, 3)``, squashed.
            prompts: class position to its prompts.
            planes: float32 ``(classes, GRID, GRID)`` to fill; a class without a prompt stays zero.
        """
        for position, shots in prompts.items():
            full = _seggpt.region_probability(self.model, query, shots, self.feature_ensemble)
            planes[position] = _example_regions.pool_to_grid(full, GRID)
