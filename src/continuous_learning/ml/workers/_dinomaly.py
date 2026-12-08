"""The decoder and the losses of the Dinomaly worker (``ano-dinomaly``), torch.

Dinomaly (Guo et al., CVPR 2025) keeps a pretrained DINOv2 encoder frozen and trains a light reconstruction
decoder on Normal images only: a defect is where the decoder cannot rebuild what the encoder sees.

- The encoder gives the patch tokens of ``LAYERS`` of its blocks (the middle ones).
- The **bottleneck** is a small MLP over the tokens of all those layers joined, with dropout on its input
  (the "noisy bottleneck": it keeps the decoder from copying the encoder).
- The **decoder** is a stack of transformer blocks; block ``i`` rebuilds the tokens of encoder layer ``i``
  counted from the last.
- The distance of a patch is ``1 - cosine`` between the encoder tokens and the decoder tokens, taken on
  two groups of layers (each group is the mean of its layers).

``loss`` pays less attention to the patches that are already well rebuilt (the "hard mining" of the
paper); ``maps`` gives the distance of every patch. The module imports torch, so it runs in the ML Python
only.
"""

import torch
from timm.models.vision_transformer import Block
from torch import nn

LAYERS = tuple(range(2, 10))  # the encoder blocks whose tokens are rebuilt (8 of the 12)
GROUPS = ((0, 4), (4, 8))  # the layers each group averages
DROPOUT = 0.2  # of the bottleneck input
EASY_WEIGHT = 0.1  # weight of a patch whose distance is below the hard quantile
HARD_QUANTILE = 0.9  # patches above this quantile of the distances keep their full weight
HEADS_DIM = 64  # width of an attention head


class Reconstructor(nn.Module):  # type: ignore[misc,unused-ignore]
    """The bottleneck and the decoder.

    Args:
        dim: the width of the encoder tokens.
        layers: how many encoder layers are rebuilt.
    """

    def __init__(self, dim: int, layers: int = len(LAYERS)) -> None:
        super().__init__()
        self.noise = nn.Dropout(DROPOUT)
        self.bottleneck = nn.Sequential(
            nn.Linear(dim * layers, dim * 4), nn.GELU(), nn.Dropout(DROPOUT), nn.Linear(dim * 4, dim)
        )
        self.blocks = nn.ModuleList(
            [Block(dim, max(1, dim // HEADS_DIM), mlp_ratio=4.0, qkv_bias=True) for _ in range(layers)]
        )

    def forward(self, features: list[torch.Tensor]) -> list[torch.Tensor]:
        """Rebuild the encoder tokens.

        Args:
            features: the encoder tokens of each layer, each ``(B, N, dim)``.

        Returns:
            The decoder tokens, block by block, each ``(B, N, dim)``.
        """
        tokens = self.bottleneck(self.noise(torch.cat(features, dim=2)))
        rebuilt = []
        for block in self.blocks:
            tokens = block(tokens)
            rebuilt.append(tokens)
        return rebuilt


def distances(encoded: list[torch.Tensor], decoded: list[torch.Tensor]) -> torch.Tensor:
    """Give the distance of every patch between the encoder and the decoder tokens.

    Args:
        encoded: the encoder tokens of each layer, each ``(B, N, dim)``.
        decoded: the decoder tokens, block by block (block ``i`` against the layer ``i`` from the last).

    Returns:
        ``(groups, B, N)``: ``1 - cosine`` of the mean tokens of each group of layers.
    """
    paired = list(zip(encoded, reversed(decoded), strict=True))
    found = []
    for first, last in GROUPS:
        enc = torch.stack([item[0] for item in paired[first:last]]).mean(dim=0)
        dec = torch.stack([item[1] for item in paired[first:last]]).mean(dim=0)
        found.append(1.0 - torch.nn.functional.cosine_similarity(enc, dec, dim=2))
    return torch.stack(found)


def loss(encoded: list[torch.Tensor], decoded: list[torch.Tensor]) -> torch.Tensor:
    """Give the training loss: the mean distance, with the well rebuilt patches weighed down.

    Args:
        encoded: the encoder tokens of each layer.
        decoded: the decoder tokens.

    Returns:
        A scalar tensor.
    """
    found = distances(encoded, decoded)
    threshold = torch.quantile(found.detach().flatten(), HARD_QUANTILE)
    weight = torch.where(found.detach() >= threshold, 1.0, EASY_WEIGHT)
    return (found * weight).mean()


def maps(encoded: list[torch.Tensor], decoded: list[torch.Tensor], side: int) -> torch.Tensor:
    """Give the anomaly map of each image: the mean distance of its groups on the patch grid.

    Args:
        encoded: the encoder tokens of each layer.
        decoded: the decoder tokens.
        side: the patches on a side of the grid.

    Returns:
        ``(B, side, side)``.
    """
    return distances(encoded, decoded).mean(dim=0).reshape(-1, side, side)
