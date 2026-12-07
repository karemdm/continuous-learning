"""The worker of ``sem-matching-insid3``: regions by matching on frozen DINOv3 patch tokens (torch + timm).

It shares everything with ``sem-memory-dense`` (``dense_regions.py``): the patch grids (16 pixels a patch with
DINOv3), the patch cache, the patch labels painted from the masks and the output files
(``regions/<image id>.npz``). Only the head differs, as in the training-free in-context segmentation of
INSID3: no weight is learned; the support gives one prototype per label (the mean of its patch tokens, after
removing the mean token of the support) and each patch of a new image takes the softmax of its distances to
the prototypes (``_dense_head.prototype_layers``). The threshold of each class is still chosen on the support
only. Nothing is trained and nothing is downloaded: the server verified the DINOv3 weights file of the
component.

Spec: as ``dense_regions.py`` without ``head``.
"""

from typing import Any

import _dense_head
import dense_regions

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
