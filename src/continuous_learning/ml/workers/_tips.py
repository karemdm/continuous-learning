"""The image tower of TIPS and TIPSv2 (Google DeepMind), for the backbone worker.

A compact PyTorch copy of the vision transformer of https://github.com/google-deepmind/tips (Apache-2.0,
Copyright Google LLC), reduced to what the image tower needs: the DINOv2-style transformer (layer scale, plain
MLP) with one class token and one register token, and the tensor names of the published ``*_vision.npz``
checkpoints, so those files load unchanged. The checkpoint is read as plain arrays (``numpy.load`` with
``allow_pickle=False``): no code comes with it, and no remote code is run.

The embedding is the first class token after the last norm, the image vector the network aligns with its text
in training (the model card of TIPSv2 uses it for zero-shot classification). Pixels are in ``[0, 1]`` with no
mean and std. The position embeddings are resampled to the input size.
"""

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

LAYER_NORM_EPS = 1e-6
MLP_RATIO = 4
PATCH_SIZE = 14
LAYER_SCALE = 1.0  # the checkpoints hold their own layer-scale values; this only creates the parameters
SHAPES = {  # name -> (embedding length, blocks, heads)
    "vit_small": (384, 12, 6),
    "vit_base": (768, 12, 12),
    "vit_large": (1024, 24, 16),
}


class LayerScale(nn.Module):  # type: ignore[misc,unused-ignore]  # torch is Any where it is not installed
    """A learned scale per channel.

    Args:
        dim: the channels.
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.gamma = nn.Parameter(LAYER_SCALE * torch.ones(dim))

    def forward(self, x: Any) -> Any:
        """Scale a batch of tokens.

        Args:
            x: ``(N, tokens, dim)``.

        Returns:
            The scaled tokens.
        """
        return x * self.gamma


class Attention(nn.Module):  # type: ignore[misc,unused-ignore]  # torch is Any where it is not installed
    """Multi-head self-attention with one fused projection.

    Args:
        dim: the channels.
        heads: the number of heads.
    """

    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: Any) -> Any:
        """Mix the tokens.

        Args:
            x: ``(N, tokens, dim)``.

        Returns:
            ``(N, tokens, dim)``.
        """
        batch, tokens, dim = x.shape
        qkv = self.qkv(x).reshape(batch, tokens, 3, self.heads, dim // self.heads).permute(2, 0, 3, 1, 4)
        mixed = torch.nn.functional.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2])
        return self.proj(mixed.transpose(1, 2).reshape(batch, tokens, dim))


class Mlp(nn.Module):  # type: ignore[misc,unused-ignore]  # torch is Any where it is not installed
    """The feed-forward layer.

    Args:
        dim: the channels.
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, dim * MLP_RATIO)
        self.fc2 = nn.Linear(dim * MLP_RATIO, dim)

    def forward(self, x: Any) -> Any:
        """Apply the layer.

        Args:
            x: ``(N, tokens, dim)``.

        Returns:
            ``(N, tokens, dim)``.
        """
        return self.fc2(torch.nn.functional.gelu(self.fc1(x)))


class Block(nn.Module):  # type: ignore[misc,unused-ignore]  # torch is Any where it is not installed
    """A transformer block: attention then feed-forward, each with a layer scale and a residual.

    Args:
        dim: the channels.
        heads: the number of heads.
    """

    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=LAYER_NORM_EPS)
        self.attn = Attention(dim, heads)
        self.ls1 = LayerScale(dim)
        self.norm2 = nn.LayerNorm(dim, eps=LAYER_NORM_EPS)
        self.mlp = Mlp(dim)
        self.ls2 = LayerScale(dim)

    def forward(self, x: Any) -> Any:
        """Apply the block.

        Args:
            x: ``(N, tokens, dim)``.

        Returns:
            ``(N, tokens, dim)``.
        """
        x = x + self.ls1(self.attn(self.norm1(x)))
        return x + self.ls2(self.mlp(self.norm2(x)))


class PatchEmbed(nn.Module):  # type: ignore[misc,unused-ignore]  # torch is Any where it is not installed
    """The patch projection.

    Args:
        dim: the channels.
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.proj = nn.Conv2d(3, dim, kernel_size=PATCH_SIZE, stride=PATCH_SIZE)


class ImageTower(nn.Module):  # type: ignore[misc,unused-ignore]  # torch is Any where it is not installed
    """The vision transformer of TIPS: patches, a class token and a register token, blocks and a last norm.

    Args:
        shape: a key of ``SHAPES``.
        grid: the side of the grid of position embeddings the checkpoint holds (patches per side).
    """

    def __init__(self, shape: str, grid: int) -> None:
        super().__init__()
        dim, depth, heads = SHAPES[shape]
        self.grid = grid
        self.patch_embed = PatchEmbed(dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.register_tokens = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, grid * grid + 1, dim))
        self.blocks = nn.ModuleList([Block(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim, eps=LAYER_NORM_EPS)
        self.mask_token = nn.Parameter(torch.zeros(1, dim))  # in the checkpoints; unused here

    def position_embeddings(self, side: int) -> Any:
        """Give the position embeddings for a grid of ``side`` x ``side`` patches.

        Args:
            side: the patches per side of the input.

        Returns:
            ``(1, 1 + side * side, dim)``.
        """
        if side == self.grid:
            return self.pos_embed
        cls_pos, patch_pos = self.pos_embed[:, :1], self.pos_embed[:, 1:]
        dim = patch_pos.shape[-1]
        grid = patch_pos.reshape(1, self.grid, self.grid, dim).permute(0, 3, 1, 2)
        shrinks = side < self.grid  # the anti-aliasing only changes a reduction (and ONNX has no op for it)
        grid = torch.nn.functional.interpolate(grid, size=(side, side), mode="bilinear", antialias=shrinks)
        return torch.cat((cls_pos, grid.permute(0, 2, 3, 1).reshape(1, side * side, dim)), dim=1)

    def forward(self, image: Any) -> Any:
        """Embed a batch.

        Args:
            image: float32 ``(N, 3, size, size)`` in ``[0, 1]``, ``size`` a multiple of 14.

        Returns:
            float32 ``(N, dim)``: the first class token after the last norm, not yet normalised.
        """
        patches = self.patch_embed.proj(image)
        side = patches.shape[-1]
        patches = patches.flatten(2).transpose(1, 2)
        tokens = torch.cat((self.cls_token.expand(patches.shape[0], -1, -1), patches), dim=1)
        tokens = tokens + self.position_embeddings(side)
        tokens = torch.cat(
            (tokens[:, :1], self.register_tokens.expand(patches.shape[0], -1, -1), tokens[:, 1:]), dim=1
        )
        for block in self.blocks:
            tokens = block(tokens)
        first: Any = self.norm(tokens)[:, 0]
        return first


def grid_of(arrays: dict[str, np.ndarray]) -> int:
    """Read the side of the position-embedding grid of a checkpoint.

    Args:
        arrays: the tensors of the checkpoint.

    Returns:
        The patches per side.
    """
    return math.isqrt(int(arrays["pos_embed"].shape[1]) - 1)


def build_image_tower(shape: str, grid: int, weights: Path | None) -> Any:
    """Build the image tower.

    Args:
        shape: a key of ``SHAPES`` (``vit_small``).
        grid: the side of the position-embedding grid when ``weights`` is None (random weights, tests); the
            checkpoint decides otherwise.
        weights: the ``*_vision.npz`` file, or None for random weights.

    Returns:
        The tower in evaluation mode: float32 ``(N, 3, size, size)`` to ``(N, dim)``.
    """
    if weights is None:
        return ImageTower(shape, grid).eval()
    with np.load(str(weights), allow_pickle=False) as stored:
        arrays = {name: stored[name] for name in stored.files}
    tower = ImageTower(shape, grid_of(arrays))
    tower.load_state_dict({name: torch.from_numpy(value) for name, value in arrays.items()})
    return tower.eval()
