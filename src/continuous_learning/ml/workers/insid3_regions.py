"""The worker of ``sem-matching-insid3``: regions by matching on frozen DINOv3 patch tokens (torch + timm).

It shares everything with ``sem-memory-dense`` (``dense_regions.py``): the patch grids (16 pixels a patch with
DINOv3), the patch cache, the patch labels painted from the masks and the output files
(``regions/<image id>.npz``). Only the head differs, as in the training-free in-context segmentation of
INSID3: no weight is learned; the support gives one prototype per label (the mean of its patch tokens, after
removing the mean token of the support) and each patch of a new image takes the softmax of its distances to
the prototypes (``_dense_head.prototype_layers``). The threshold of each class is still chosen on the support
only. Nothing is trained and nothing is downloaded: the server verified the DINOv3 weights file of the
component.

Since nothing is fitted, each support image the levels can count is also scored with the prototypes of the
other images (``support.regions/``, ``_dense_head.prototype_without``): the standardisation and the prototypes
are exactly those of the rest, the thresholds those of the whole support.

Spec: as ``dense_regions.py`` without ``head``.
"""

from collections.abc import Callable
from functools import partial
from typing import Any

import _dense_head
import dense_regions
import numpy as np

DEFAULT_MODEL = "vit_small_patch16_dinov3.lvd1689m"


class Family(dense_regions.Family):  # type: ignore[misc]
    """The ``sem-matching-insid3`` worker.

    Args:
        spec: the content of ``spec.json``.
    """

    default_model = DEFAULT_MODEL

    def __init__(self, spec: dict[str, Any]) -> None:
        """Read the parameters of the dense family and use the prototype head.

        Args:
            spec: the content of ``spec.json``.
        """
        super().__init__(spec)
        self.kind = _dense_head.PROTOTYPE

    def support_heads(
        self, head: _dense_head.Head, tokens: np.ndarray, labels: np.ndarray, owners: np.ndarray
    ) -> Callable[[int], Any]:
        """Build the prototype head again without one support image, from the sums of the support.

        Args:
            head: the head of the whole support (its thresholds are kept).
            tokens: float32 ``(N, dim)``, the labelled patches of the support.
            labels: int ``(N,)``.
            owners: int ``(N,)``, the support image of each patch.

        Returns:
            The support image to its head (``_dense_head.prototype_without``), None when no patch of another
            image is left.
        """
        sums = _dense_head.prototype_sums(tokens, labels, owners, len(self.classes) + 1)
        return partial(_dense_head.prototype_without, sums, thresholds=head.thresholds)
