"""The D-FINE network of ``det-finetune-dfine``, through ``transformers`` (``DFineForObjectDetection``).

D-FINE is a real-time DETR with an HGNetV2 backbone: it has the same loss contract (labels as relative
``(cx, cy, w, h)`` boxes and class numbers, Hungarian matching), the same outputs (sigmoid class logits and
relative boxes for each of the 300 queries) and the same files as RF-DETR, so ``DFineEngine`` keeps the loop,
the optimiser, the prediction, the weights and the export of ``_rfdetr.RfDetrEngine`` and changes only:

- the classes of ``transformers`` it builds (``DFineConfig``, ``DFineForObjectDetection``);
- the input side: a multiple of 32 (the largest stride of the backbone), 640 for every variant;
- the backbone learns at a tenth of the learning rate of the rest, as in the recipes of the authors for the
  larger variants, which keeps the pretrained features on a small dataset;
- the export needs no fixed position table (the anchors and positions follow the input size).

The images are scaled to ``[0, 1]`` without a mean and a standard deviation (``mean`` 0, ``std`` 1 in the
component), as the authors trained them.
"""

from typing import Any

from _rfdetr import RfDetrEngine, fit_resolution

STRIDE = 32  # the largest stride of the backbone: every input side is a multiple of it
CHECK_SIZE = 320  # enough anchors for the 300 queries with the two levels of the Nano variant
BACKBONE_LR_FACTOR = 0.1


class DFineEngine(RfDetrEngine):  # type: ignore[misc,unused-ignore]  # a sibling module is Any to mypy
    """D-FINE from ``transformers``, trained and run on one device.

    Args:
        spec: the content of ``spec.json``.
    """

    CONFIG_CLASS = "DFineConfig"
    MODEL_CLASS = "DFineForObjectDetection"
    BACKBONE_FACTOR = BACKBONE_LR_FACTOR
    LAYER_DECAY = 1.0  # the HGNetV2 backbone learns at one rate
    KEEP_CLASS_ROWS = False  # the new class heads of D-FINE already learn from the start

    def fit_size(self, asked: int) -> int:
        """Give the input side the network runs at for a resolution asked for.

        Args:
            asked: the resolution, in pixels.

        Returns:
            The nearest multiple of ``STRIDE``.
        """
        return int(fit_resolution(asked, STRIDE))

    def check_size(self) -> int:
        """Give the input side of the self-check.

        Returns:
            ``CHECK_SIZE``.
        """
        return CHECK_SIZE

    def prepare_export(self, torch: Any) -> None:
        """Nothing to fix: the anchors and the positions of D-FINE follow the traced input.

        Args:
            torch: the ``torch`` module (unused).
        """
