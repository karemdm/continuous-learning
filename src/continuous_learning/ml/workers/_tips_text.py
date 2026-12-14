"""The text tower of TIPS and TIPSv2 (Google DeepMind), for the text worker.

A compact PyTorch copy of ``pytorch/text_encoder.py`` of https://github.com/google-deepmind/tips (Apache-2.0,
Copyright Google LLC): token embeddings scaled by the square root of the width, sinusoidal positions, a
transformer whose blocks mask the padding (attention, and the ReLU MLP before and after its projection), a
last norm and the mean over the tokens that are not padding. The tensor names are those of the published
``*_text.npz`` checkpoints, read as plain arrays (``numpy.load`` with ``allow_pickle=False``). The text is
lower-cased and split by the SentencePiece model of TIPS (``_spm.py``), 64 tokens at most, padding id 0.
"""

import math
from pathlib import Path
from typing import Any

import _spm
import numpy as np
import torch
from torch import nn

MAX_TOKENS = 64
VOCAB = 32000
SHAPES = {  # the size letter of the image tower -> (width, MLP width, heads, blocks); the same for TIPSv2
    "S": (384, 1536, 6, 12),
    "B": (768, 3072, 12, 12),
    "L": (1024, 4096, 16, 12),
}
DROPPED = ("temperature", "temperature_contrastive")  # scalars of the checkpoint the tower does not use


class Mlp(nn.Module):  # type: ignore[misc,unused-ignore]  # torch is Any where it is not installed
    """The feed-forward part of a block, masked before and after its projection.

    Args:
        width: the token width.
        hidden: the hidden width.
    """

    def __init__(self, width: int, hidden: int) -> None:
        super().__init__()
        self.c_fc = nn.Linear(width, hidden)
        self.c_proj = nn.Linear(hidden, width)

    def forward(self, x: Any, keep: Any) -> Any:
        """Run it.

        Args:
            x: ``(L, N, width)``.
            keep: ``(L, N)``, 1 for a token and 0 for padding.

        Returns:
            ``(L, N, width)``.
        """
        hidden = torch.relu(self.c_fc(x)) * keep[..., None]
        return self.c_proj(hidden) * keep[..., None]


class Block(nn.Module):  # type: ignore[misc,unused-ignore]
    """A residual attention block.

    Args:
        width: the token width.
        hidden: the MLP width.
        heads: the attention heads.
    """

    def __init__(self, width: int, hidden: int, heads: int) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(width, heads)
        self.ln_1 = nn.LayerNorm(width)
        self.mlp = Mlp(width, hidden)
        self.ln_2 = nn.LayerNorm(width)

    def forward(self, x: Any, keep: Any) -> Any:
        """Run it.

        Args:
            x: ``(L, N, width)``.
            keep: ``(L, N)``, 1 for a token and 0 for padding.

        Returns:
            ``(L, N, width)``.
        """
        normed = self.ln_1(x)
        padding = keep.permute(1, 0) == 0  # (N, L): the keys no query may look at
        x = x + self.attn(normed, normed, normed, need_weights=False, key_padding_mask=padding)[0]
        return x + self.mlp(self.ln_2(x), keep)


class Blocks(nn.Module):  # type: ignore[misc,unused-ignore]
    """The blocks, under the name the checkpoints use (``transformer.resblocks.<n>``).

    Args:
        width: the token width.
        hidden: the MLP width.
        heads: the attention heads.
        depth: the blocks.
    """

    def __init__(self, width: int, hidden: int, heads: int, depth: int) -> None:
        super().__init__()
        self.resblocks = nn.ModuleList([Block(width, hidden, heads) for _ in range(depth)])


def positions(length: int, width: int) -> Any:
    """Give the sinusoidal position embeddings of TIPS (sines then cosines, timescales 1 to 10 000).

    Args:
        length: the tokens.
        width: the token width.

    Returns:
        ``(1, length, width)``.
    """
    count = width // 2
    step = math.log(10_000.0) / max(count - 1, 1)
    inverse = torch.exp(torch.arange(count, dtype=torch.float32) * -step)
    scaled = torch.arange(length, dtype=torch.float32)[None, :, None] * inverse[None, None, :]
    signal = torch.cat((torch.sin(scaled), torch.cos(scaled)), dim=2)
    return nn.functional.pad(signal, (0, width % 2))


class TextTower(nn.Module):  # type: ignore[misc,unused-ignore]
    """The text encoder of TIPS.

    Args:
        size: a key of ``SHAPES``.
    """

    def __init__(self, size: str) -> None:
        super().__init__()
        width, hidden, heads, depth = SHAPES[size]
        self.width = width
        self.token_embedding = nn.Embedding(VOCAB, width)
        self.transformer = Blocks(width, hidden, heads, depth)
        self.ln_final = nn.LayerNorm(width)

    def forward(self, ids: Any) -> Any:
        """Embed a batch of token ids.

        Args:
            ids: int64 ``(N, L)``, 0 for padding.

        Returns:
            float32 ``(N, width)``: the mean of the tokens that are not padding, not yet normalised.
        """
        keep = (ids != 0).to(torch.float32)
        x = self.token_embedding(ids) * math.sqrt(self.width) + positions(ids.shape[1], self.width)
        x = x.permute(1, 0, 2)
        mask = keep.permute(1, 0)
        for block in self.transformer.resblocks:
            x = block(x, mask)
        x = self.ln_final(x.permute(1, 0, 2)) * keep[..., None]
        return x.sum(dim=1) / (keep.sum(dim=1, keepdim=True) + 1e-8)


def build_text_tower(size: str, weights: Path | None) -> Any:
    """Build the text tower.

    Args:
        size: a key of ``SHAPES``.
        weights: the ``*_text.npz`` file, or None for random weights (tests).

    Returns:
        The tower in evaluation mode.
    """
    tower = TextTower(size)
    if weights is not None:
        with np.load(str(weights), allow_pickle=False) as stored:
            state = {name: torch.from_numpy(stored[name]) for name in stored.files if name not in DROPPED}
        tower.load_state_dict(state)
    return tower.eval()


def tokenize(model: Any, texts: list[str]) -> Any:
    """Turn texts into the padded ids of the tower.

    Args:
        model: the ``_spm.Bpe`` of TIPS.
        texts: the texts.

    Returns:
        int64 ``(N, MAX_TOKENS)``.
    """
    rows = [model.encode(text.lower())[:MAX_TOKENS] for text in texts]
    ids = np.zeros((len(rows), MAX_TOKENS), dtype=np.int64)
    for number, row in enumerate(rows):
        ids[number, : len(row)] = row
    return torch.from_numpy(ids)


def load_tokenizer(path: Path) -> Any:
    """Read the SentencePiece model of TIPS.

    Args:
        path: ``tokenizer.model``.

    Returns:
        The ``_spm.Bpe``.
    """
    return _spm.Bpe(path)
