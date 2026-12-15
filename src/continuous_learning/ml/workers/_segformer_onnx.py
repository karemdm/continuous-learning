"""The ONNX wrapper of ``sem-finetune-segformer``: the softmax of a SegFormer at the side of its input.

Apart from ``_segformer`` because it subclasses ``torch.nn.Module`` and so imports ``torch`` when it loads;
``_segformer.SegformerEngine.export`` loads it only when it exports.
"""

from typing import Any

import torch


class Stretched(torch.nn.Module):  # type: ignore[misc,unused-ignore]
    """A SegFormer that answers the softmax over its planes at the side of its input.

    Args:
        net: the ``SegformerForSemanticSegmentation``.
    """

    def __init__(self, net: Any) -> None:
        super().__init__()
        self.net = net

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """Run the network.

        Args:
            image: float ``(N, 3, size, size)``.

        Returns:
            float ``(N, classes + 1, size, size)``, the softmax over the planes (plane 0: background).
        """
        logits = self.net(pixel_values=image).logits
        stretched = torch.nn.functional.interpolate(
            logits, size=image.shape[-2:], mode="bilinear", align_corners=False
        )
        return torch.softmax(stretched, dim=1)
