"""SINE in context, for the worker of ``sem-matching-sine`` (torch + timm).

SINE (Liu et al., NeurIPS 2024, https://github.com/aim-uofa/SINE) segments a new image from a few example
images with their masks in one pass: a frozen DINOv2 ViT-L/14 encodes every image, the features of the
examples are pooled inside their masks into queries, and a matching transformer (``MFormer``) decodes masks of
the new image with a class score each. This module ports the inference of few-shot semantic segmentation of
SINE (``inference_fss/model`` and ``tools/eval_fss.py`` at commit
``5fb537fd576906e340560aaaf3675da3e98f1181``): one class at a time, its examples as the references, the
semantic map as the sum of the masks weighted by their class probability. Nothing is trained here; no code is
run from the checkpoint.

The encoder is the DINOv2 ViT-L/14 of ``timm`` with the weights of the SINE checkpoint; the position embedding
is stretched as the original DINOv2 does it. An image is squashed to ``IMAGE`` pixels (bilinear), normalised
and padded with zeros at the bottom and the right to ``PAD`` pixels, as SINE does. ``tiny`` builds a very
small network with random weights, for the tests.

The decoder is a port of ``inference_fss/model/transformer_decoder/mformer.py`` and
``inference_fss/model/image_encoder/dinov2.py`` of SINE, under its licence (the README of SINE adds: for
academic use; commercial use needs the authors; the arXiv listing of the paper shows CC BY-NC-ND 4.0):

    The 2-Clause BSD License. Copyright (c) 2024 Advanced Intelligent Machines (AIM). Redistribution and use
    in source and binary forms, with or without modification, are permitted provided that the following
    conditions are met: 1. Redistributions of source code must retain the above copyright notice, this list of
    conditions and the following disclaimer. 2. Redistributions in binary form must reproduce the above
    copyright notice, this list of conditions and the following disclaimer in the documentation and/or other
    materials provided with the distribution. THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND
    CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
    WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE
    COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
    CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF
    USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
    CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
    OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

Its position encoding comes from Mask2Former and DETR (Copyright (c) Facebook, Inc. and its affiliates,
Apache-2.0).
"""

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import timm
import torch
import torch.nn.functional as F
from torch import nn

IMAGE = 518  # the side an image is squashed to
PAD = 896  # the side of the canvas the image is padded to (top left), as SINE does
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
PATCH = 14
ENCODER = "vit_large_patch14_dinov2"


@dataclass(frozen=True)
class Shape:
    """The sizes of the network.

    Attributes:
        embed: the width of the DINOv2 tokens.
        depth: the blocks of DINOv2.
        heads: the heads of DINOv2.
        features: the width of the features after the neck.
        layers: the layers of the decoder.
        decoder_heads: its heads.
        mlp: the width of its feed-forward layers.
        queries: its instance queries.
    """

    embed: int = 1024
    depth: int = 24
    heads: int = 16
    features: int = 256
    layers: int = 6
    decoder_heads: int = 8
    mlp: int = 2048
    queries: int = 200


LARGE = Shape()
TINY = Shape(embed=32, depth=2, heads=2, features=32, layers=2, decoder_heads=2, mlp=64, queries=10)
QUERY_CHUNK = 50  # instance masks stretched to the canvas at a time (memory)


class LayerNorm2d(nn.Module):  # type: ignore[misc,unused-ignore]
    """A layer norm over the channels of a ``(B, C, H, W)`` map (detectron2's ``LayerNorm``).

    Args:
        channels: the channels.
        eps: added to the variance.
    """

    def __init__(self, channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalise the channels.

        Args:
            x: ``(B, C, H, W)``.

        Returns:
            The same shape.
        """
        mean = x.mean(1, keepdim=True)
        var = (x - mean).pow(2).mean(1, keepdim=True)
        x = (x - mean) / torch.sqrt(var + self.eps)
        out: torch.Tensor = self.weight[:, None, None] * x + self.bias[:, None, None]
        return out


class ImageEncoder(nn.Module):  # type: ignore[misc,unused-ignore]
    """DINOv2 without its last norm, then a neck to ``features`` channels (SINE's ``DINOv2EncoderViT``).

    Args:
        encoder: the timm DINOv2.
        features: the channels of the output.
    """

    def __init__(self, encoder: Any, features: int) -> None:
        super().__init__()
        self.encoder = encoder
        width = int(encoder.embed_dim)
        self.neck = nn.Sequential(
            nn.Conv2d(width, features, kernel_size=1, bias=False),
            LayerNorm2d(features),
            nn.Conv2d(features, features, kernel_size=3, padding=1, bias=False),
            LayerNorm2d(features),
        )

    def positions(self, rows: int, cols: int) -> torch.Tensor:
        """Stretch the position embedding to a grid of patches, as the original DINOv2 does.

        Args:
            rows: patches down.
            cols: patches across.

        Returns:
            ``(1, 1 + rows * cols, width)``.
        """
        pos: torch.Tensor = self.encoder.pos_embed.float()
        cls_pos, patch_pos = pos[:, :1], pos[:, 1:]
        count = patch_pos.shape[1]
        side = int(math.sqrt(count))
        width = patch_pos.shape[-1]
        if rows * cols == count and rows == cols:
            return pos
        grid = patch_pos.reshape(1, side, side, width).permute(0, 3, 1, 2)
        stretched = F.interpolate(
            grid, scale_factor=((cols + 0.1) / side, (rows + 0.1) / side), mode="bicubic"
        )
        stretched = stretched.permute(0, 2, 3, 1).reshape(1, -1, width)
        return torch.cat((cls_pos, stretched), dim=1)

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        """Encode images.

        Args:
            pixels: ``(B, 3, H, W)``, sides multiples of 14.

        Returns:
            ``(B, features, H / 14, W / 14)``.
        """
        batch, _, height, width = pixels.shape
        rows, cols = height // PATCH, width // PATCH
        tokens = self.encoder.patch_embed(pixels)
        if tokens.ndim == 4:
            tokens = tokens.flatten(1, 2)
        tokens = torch.cat((self.encoder.cls_token.expand(batch, -1, -1), tokens), dim=1)
        tokens = tokens + self.positions(rows, cols).to(tokens.dtype)
        for block in self.encoder.blocks:
            tokens = block(tokens)
        grid = tokens[:, 1:].permute(0, 2, 1).reshape(batch, -1, rows, cols)
        out: torch.Tensor = self.neck(grid)
        return out


class SelfAttentionLayer(nn.Module):  # type: ignore[misc,unused-ignore]
    """Pre-norm self attention with a residual (Mask2Former).

    Args:
        width: the width of the queries.
        heads: the heads.
    """

    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.self_attn = nn.MultiheadAttention(width, heads, dropout=0.0)
        self.norm = nn.LayerNorm(width)

    def forward(self, tgt: torch.Tensor, mask: torch.Tensor | None, pos: torch.Tensor | None) -> torch.Tensor:
        """Attend among the queries.

        Args:
            tgt: ``(Q, B, C)``.
            mask: a boolean attention mask (True: not allowed), or None.
            pos: their position embedding, or None.

        Returns:
            The same shape.
        """
        normed = self.norm(tgt)
        q = k = normed if pos is None else normed + pos
        out: torch.Tensor = tgt + self.self_attn(q, k, value=normed, attn_mask=mask)[0]
        return out


class CrossAttentionLayer(nn.Module):  # type: ignore[misc,unused-ignore]
    """Pre-norm (or post-norm) cross attention with a residual (Mask2Former).

    Args:
        width: the width of the queries.
        heads: the heads.
        pre_norm: normalise before (decoder) or after (fusion).
    """

    def __init__(self, width: int, heads: int, pre_norm: bool) -> None:
        super().__init__()
        self.multihead_attn = nn.MultiheadAttention(width, heads, dropout=0.0)
        self.norm = nn.LayerNorm(width)
        self.pre_norm = pre_norm

    def forward(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        mask: torch.Tensor | None,
        pos: torch.Tensor | None,
        query_pos: torch.Tensor | None,
    ) -> torch.Tensor:
        """Attend from the queries to the memory.

        Args:
            tgt: ``(Q, B, C)``.
            memory: ``(N, B, C)``.
            mask: a boolean attention mask (True: not allowed), or None.
            pos: the position embedding of the memory, or None.
            query_pos: the position embedding of the queries, or None.

        Returns:
            The shape of ``tgt``.
        """
        key = memory if pos is None else memory + pos
        if self.pre_norm:
            normed = self.norm(tgt)
            query = normed if query_pos is None else normed + query_pos
            out: torch.Tensor = tgt + self.multihead_attn(query, key, value=memory, attn_mask=mask)[0]
            return out
        query = tgt if query_pos is None else tgt + query_pos
        post: torch.Tensor = self.norm(tgt + self.multihead_attn(query, key, value=memory, attn_mask=mask)[0])
        return post


class SelfAttentionPost(SelfAttentionLayer):
    """Post-norm self attention (the fusion layers of SINE)."""

    def forward(self, tgt: torch.Tensor, mask: torch.Tensor | None, pos: torch.Tensor | None) -> torch.Tensor:
        """Attend among the queries, then normalise.

        Args:
            tgt: ``(Q, B, C)``.
            mask: a boolean attention mask, or None.
            pos: their position embedding, or None.

        Returns:
            The same shape.
        """
        q = k = tgt if pos is None else tgt + pos
        out: torch.Tensor = self.norm(tgt + self.self_attn(q, k, value=tgt, attn_mask=mask)[0])
        return out


class FFNLayer(nn.Module):  # type: ignore[misc,unused-ignore]
    """A feed-forward layer with a residual, pre-norm or post-norm (Mask2Former).

    Args:
        width: the width.
        hidden: the hidden width.
        pre_norm: normalise before or after.
    """

    def __init__(self, width: int, hidden: int, pre_norm: bool) -> None:
        super().__init__()
        self.linear1 = nn.Linear(width, hidden)
        self.linear2 = nn.Linear(hidden, width)
        self.norm = nn.LayerNorm(width)
        self.pre_norm = pre_norm

    def forward(self, tgt: torch.Tensor) -> torch.Tensor:
        """Apply the layer.

        Args:
            tgt: ``(..., width)``.

        Returns:
            The same shape.
        """
        if self.pre_norm:
            out: torch.Tensor = tgt + self.linear2(F.relu(self.linear1(self.norm(tgt))))
            return out
        post: torch.Tensor = self.norm(tgt + self.linear2(F.relu(self.linear1(tgt))))
        return post


class MLP(nn.Module):  # type: ignore[misc,unused-ignore]
    """A small multi-layer perceptron with ReLU between the layers.

    Args:
        width: the input width.
        hidden: the hidden width.
        out: the output width.
        layers: the number of layers.
    """

    def __init__(self, width: int, hidden: int, out: int, layers: int) -> None:
        super().__init__()
        sizes = [hidden] * (layers - 1)
        self.layers = nn.ModuleList(
            nn.Linear(a, b) for a, b in zip([width, *sizes], [*sizes, out], strict=True)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the layers.

        Args:
            x: ``(..., width)``.

        Returns:
            ``(..., out)``.
        """
        last = len(self.layers) - 1
        for number, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if number < last else layer(x)
        return x


class FusionLayer(nn.Module):  # type: ignore[misc,unused-ignore]
    """Self attention, cross attention and feed-forward, post-norm (SINE's ``TransformerEncoderLayer``).

    Args:
        width: the width.
        heads: the heads.
        hidden: the feed-forward width.
    """

    def __init__(self, width: int, heads: int, hidden: int) -> None:
        super().__init__()
        self.transformer_self_attention_layer = SelfAttentionPost(width, heads)
        self.transformer_cross_attention_layer = CrossAttentionLayer(width, heads, pre_norm=False)
        self.transformer_ffn_layer = FFNLayer(width, hidden, pre_norm=False)

    def forward(self, output: torch.Tensor, image_feat: torch.Tensor) -> torch.Tensor:
        """Update one sequence from the other.

        Args:
            output: ``(Q, B, C)``.
            image_feat: ``(N, B, C)``.

        Returns:
            The shape of ``output``.
        """
        output = self.transformer_self_attention_layer(output, None, None)
        output = self.transformer_cross_attention_layer(output, image_feat, None, None, None)
        out: torch.Tensor = self.transformer_ffn_layer(output)
        return out


class DecoderLayer(nn.Module):  # type: ignore[misc,unused-ignore]
    """One layer of the matching decoder (SINE's ``TransformerDecoderLayer``, pre-norm).

    Args:
        width: the width.
        heads: the heads.
        hidden: the feed-forward width.
    """

    def __init__(self, width: int, heads: int, hidden: int) -> None:
        super().__init__()
        self.transformer_self_attention_layer = SelfAttentionLayer(width, heads)
        self.transformer_cross_attention_layer = CrossAttentionLayer(width, heads, pre_norm=True)
        self.transformer_ffn_layer1 = FFNLayer(width, hidden, pre_norm=True)
        self.transformer_ffn_layer2 = FFNLayer(width, hidden, pre_norm=True)

    def forward(
        self,
        output: list[torch.Tensor],
        image_feat: torch.Tensor,
        query_embed: list[torch.Tensor],
        image_pe: torch.Tensor,
        sa_mask: torch.Tensor,
        ca_mask: torch.Tensor,
    ) -> list[torch.Tensor]:
        """Update the identity, instance and class queries.

        Args:
            output: ``[id (nm, B, C), ins (nq, B, C), sem (nc, B, C)]``.
            image_feat: ``(HW, B, C)``.
            query_embed: their position embeddings, in the same order.
            image_pe: the position embedding of the image.
            sa_mask: the self-attention mask.
            ca_mask: the cross-attention mask of the identity and instance queries.

        Returns:
            The three updated groups.
        """
        nm, nq, nc = (int(item.shape[0]) for item in query_embed)
        joined = self.transformer_self_attention_layer(
            torch.cat(output, dim=0), sa_mask, torch.cat(query_embed, dim=0)
        )
        out_id, out_ins, out_sem = torch.split(joined, [nm, nq, nc], dim=0)
        crossed = self.transformer_cross_attention_layer(
            torch.cat([out_id, out_ins], dim=0),
            image_feat,
            ca_mask,
            image_pe,
            torch.cat(query_embed[:2], dim=0),
        )
        out_id, out_ins = torch.split(crossed, [nm, nq], dim=0)
        return [
            self.transformer_ffn_layer1(out_id),
            self.transformer_ffn_layer1(out_ins),
            self.transformer_ffn_layer2(out_sem),
        ]


def sine_positions(x: torch.Tensor, features: int) -> torch.Tensor:
    """Give the normalised sine position embedding of a map (DETR and Mask2Former).

    Args:
        x: ``(B, C, H, W)`` (only its shape and device are read).
        features: the width of the embedding (half for each axis).

    Returns:
        ``(B, features, H, W)``.
    """
    count = features // 2
    ones = torch.ones((x.size(0), x.size(2), x.size(3)), device=x.device, dtype=torch.float32)
    y_embed = ones.cumsum(1)
    x_embed = ones.cumsum(2)
    scale, eps = 2 * math.pi, 1e-6
    y_embed = y_embed / (y_embed[:, -1:, :] + eps) * scale
    x_embed = x_embed / (x_embed[:, :, -1:] + eps) * scale
    dim_t = torch.arange(count, dtype=torch.float32, device=x.device)
    dim_t = 10000 ** (2 * (dim_t // 2) / count)
    pos_x = x_embed[:, :, :, None] / dim_t
    pos_y = y_embed[:, :, :, None] / dim_t
    pos_x = torch.stack((pos_x[:, :, :, 0::2].sin(), pos_x[:, :, :, 1::2].cos()), dim=4).flatten(3)
    pos_y = torch.stack((pos_y[:, :, :, 0::2].sin(), pos_y[:, :, :, 1::2].cos()), dim=4).flatten(3)
    return torch.cat((pos_y, pos_x), dim=3).permute(0, 3, 1, 2)


def mask_pool(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Average a feature map inside binary masks (SINE's ``MaskPooling``).

    Args:
        x: ``(B, C, H, W)``.
        mask: ``(B, Q, H, W)``, read above zero.

    Returns:
        ``(B, Q, C)``.
    """
    binary = (mask > 0).to(mask.dtype)
    denorm = binary.sum(dim=(-1, -2), keepdim=True) + 1e-8
    return torch.einsum("bchw,bqhw->bqc", x, binary / denorm)


def gaussian_filter(corr: torch.Tensor, side: int, sigma: float = 10.0) -> torch.Tensor:
    """Keep the correlation near its peak (SINE's ``apply_gaussian_kernel``).

    Args:
        corr: ``(B, n, side * side)``.
        side: the side of the grid.
        sigma: the width of the kernel, in cells.

    Returns:
        The same shape.
    """
    batch, count, _ = corr.shape
    center = corr.max(dim=2)[1]
    center_y, center_x = center // side, center % side
    axis = torch.arange(0, side, dtype=torch.float32, device=corr.device)
    y = axis.view(1, 1, side).repeat(batch, count, 1) - center_y.unsqueeze(2)
    x = axis.view(1, 1, side).repeat(batch, count, 1) - center_x.unsqueeze(2)
    y = y.unsqueeze(3).repeat(1, 1, 1, side)
    x = x.unsqueeze(2).repeat(1, 1, side, 1)
    kernel = torch.exp(-(x.pow(2) + y.pow(2)) / (2 * sigma**2))
    return (kernel * corr.view(batch, -1, side, side)).view(batch, count, -1)


class MFormer(nn.Module):  # type: ignore[misc,unused-ignore]
    """The matching decoder of SINE, for one class with its examples (the few-shot version).

    Args:
        shape: the sizes.
    """

    def __init__(self, shape: Shape) -> None:
        super().__init__()
        width = shape.features
        self.num_heads = shape.decoder_heads
        self.num_queries = shape.queries
        self.temp = nn.Parameter(torch.tensor(30.0))
        self.fusion_layers = nn.ModuleList([FusionLayer(width, shape.decoder_heads, shape.mlp)])
        self.transformer_layers = nn.ModuleList(
            [DecoderLayer(width, shape.decoder_heads, shape.mlp) for _ in range(shape.layers)]
        )
        self.decoder_norm = nn.LayerNorm(width)
        self.mask_feat_layer = nn.Sequential(
            nn.ConvTranspose2d(width, width // 2, kernel_size=2, stride=2),
            LayerNorm2d(width // 2, eps=1e-6),
            nn.GELU(),
            nn.ConvTranspose2d(width // 2, width, kernel_size=2, stride=2),
        )
        self.query_feat = nn.Embedding(shape.queries, width)
        self.query_embed = nn.Embedding(shape.queries, width)
        self.query_grained_embed = nn.Embedding(3, width)
        self.id_class_embed = nn.Linear(width, 2)
        self.neg_class_embed = nn.Embedding(1, width)
        self.mask_embed = MLP(width, width, width, 3)
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.width = width

    def heads(
        self, output: list[torch.Tensor], mask_features: torch.Tensor, size: tuple[int, int]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Give the class logits and the masks of the instance queries, and the next attention mask.

        Args:
            output: ``[id, ins, sem]`` queries, ``(n, B, C)`` each.
            mask_features: ``(B, C, h, w)``.
            size: the grid of the image features (the attention mask is made at that size).

        Returns:
            The class logits ``(B, nq, nc + 1)``, the instance masks ``(B, nq, h, w)``, the identity masks and
            the attention mask of the cross attention.
        """
        id_out, ins_out, sem_out = (self.decoder_norm(item).transpose(0, 1) for item in output)
        normed_ins = F.normalize(ins_out, dim=-1)
        normed_sem = F.normalize(sem_out, dim=-1)
        scale = torch.clamp(self.logit_scale.exp(), max=100)
        logits = scale * torch.einsum("bqc,bnc->bqn", normed_ins, normed_sem)
        id_masks = torch.einsum("bqc,bchw->bqhw", self.mask_embed(id_out), mask_features)
        ins_masks = torch.einsum("bqc,bchw->bqhw", self.mask_embed(ins_out), mask_features)
        both = torch.cat([id_masks, ins_masks], dim=1)
        attn = F.interpolate(both, size=size, mode="bilinear", align_corners=False)
        attn_mask = attn.sigmoid().flatten(2).unsqueeze(1).repeat(1, self.num_heads, 1, 1).flatten(0, 1) < 0.5
        return logits, ins_masks, id_masks, attn_mask.detach()

    def forward(
        self, ref_feature: torch.Tensor, tar_feature: torch.Tensor, ref_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Decode the masks of one class on the new image from its examples.

        Args:
            ref_feature: ``(shots, C, h, w)``, the features of the examples.
            tar_feature: ``(1, C, h, w)``, the features of the new image.
            ref_mask: ``(shots, 1, H, W)``, the masks of the examples on the canvas.

        Returns:
            The class logits ``(1, nq, 2)`` (the class and nothing) and the instance mask logits
            ``(1, nq, 4h, 4w)``.
        """
        batch, _, h, w = tar_feature.shape
        tar_mask_feature = self.mask_feat_layer(tar_feature)
        nq, nm = self.num_queries, int(ref_mask.shape[0])
        pooling_mask = F.interpolate(
            ref_mask.to(ref_feature.dtype),
            size=tar_mask_feature.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        pooling_feat = F.interpolate(
            ref_feature, size=pooling_mask.shape[-2:], mode="bilinear", align_corners=False
        )
        pooled_id = mask_pool(pooling_feat, pooling_mask).permute(1, 0, 2)  # 1, nm, c
        shots_feat = torch.cat(torch.split(pooling_feat, 1, dim=0), dim=-1)
        shots_mask = torch.cat(torch.split(pooling_mask, 1, dim=0), dim=-1)
        pooled_ins = mask_pool(shots_feat, shots_mask)  # 1, 1, c
        nc = 1
        image_feat = tar_feature.flatten(2).permute(2, 0, 1)  # HW, B, C
        refs = torch.cat([pooled_id, pooled_ins], dim=1).permute(1, 0, 2)  # Q, B, C
        for layer in self.fusion_layers:
            new_refs = layer(refs, image_feat)
            new_image = layer(image_feat, refs)
            refs, image_feat = new_refs + refs, new_image + image_feat
        image_feat = image_feat.permute(1, 0, 2)
        refs = refs.permute(1, 0, 2)
        id_query, sem_ref = refs[:, :nm], refs[:, nm:]
        image_pe = sine_positions(tar_feature, self.width).flatten(2).permute(0, 2, 1)
        corr = torch.einsum(
            "nac,nbc->nab", F.normalize(id_query, dim=-1, p=2), F.normalize(image_feat, dim=-1, p=2)
        )
        id_dist = torch.softmax(gaussian_filter(corr, h) * self.temp, dim=-1)
        id_embed = torch.einsum("nab,nbc->nac", id_dist, image_pe)
        grained = self.query_grained_embed.weight
        out_id = id_query + grained[0][None, None]
        out_ins = self.query_feat.weight.unsqueeze(0).repeat(batch, 1, 1) + grained[1][None, None]
        ins_embed = self.query_embed.weight.unsqueeze(0).repeat(batch, 1, 1)
        neg = self.neg_class_embed.weight[None].repeat(batch, 1, 1)
        out_sem = torch.cat([sem_ref, neg], dim=1) + grained[2][None, None]
        sem_embed = torch.zeros_like(out_sem)
        output = [item.permute(1, 0, 2) for item in (out_id, out_ins, out_sem)]
        query_embed = [item.permute(1, 0, 2) for item in (id_embed, ins_embed, sem_embed)]
        image_feat = image_feat.permute(1, 0, 2)
        image_pe = image_pe.permute(1, 0, 2)
        total = nm + nq + nc + 1
        sa_mask = torch.ones((total, total), device=image_feat.device)
        sa_mask[:nm, :nm] = 0
        sa_mask[nm:, nm:] = 0
        sa_bool = sa_mask[None, None].repeat(1, self.num_heads, 1, 1).flatten(0, 1) == 1
        logits, ins_masks, _, ca_mask = self.heads(output, tar_mask_feature, (h, w))
        for layer in self.transformer_layers:
            # SINE keeps the attention mask of the first prediction for every layer (the few-shot inference)
            ca_mask[torch.where(ca_mask.sum(-1) == ca_mask.shape[-1])] = False
            output = layer(output, image_feat, query_embed, image_pe, sa_bool, ca_mask)
            logits, ins_masks, _, _ = self.heads(output, tar_mask_feature, (h, w))
        return logits, ins_masks


class Sine(nn.Module):  # type: ignore[misc,unused-ignore]
    """The encoder and the decoder, named as in the SINE checkpoint.

    Args:
        encoder: the timm DINOv2.
        shape: the sizes.
    """

    def __init__(self, encoder: Any, shape: Shape) -> None:
        super().__init__()
        self.image_encoder = ImageEncoder(encoder, shape.features)
        self.transformer_decoder = MFormer(shape)


def build_model(weights: Path | None, tiny: bool, device: str) -> Sine:
    """Build SINE.

    Args:
        weights: the SINE checkpoint (``pytorch_model.bin``), or None with ``tiny``.
        tiny: build a very small network with random weights (tests).
        device: the device.

    Returns:
        The network in evaluation mode.

    Raises:
        FileNotFoundError: if the weights are needed and the file is missing.
        RuntimeError: if the checkpoint does not fit the network.
    """
    shape = TINY if tiny else LARGE
    if not tiny and (weights is None or not weights.is_file()):
        raise FileNotFoundError(f"weights file not found: {weights}")
    encoder = timm.create_model(
        ENCODER,
        pretrained=False,
        img_size=IMAGE,
        dynamic_img_size=True,
        embed_dim=shape.embed,
        depth=shape.depth,
        num_heads=shape.heads,
        num_classes=0,
    )
    model = Sine(encoder, shape)
    if not tiny and weights is not None:
        load_weights(model, weights)
    model.eval().to(device)
    return model


def load_weights(model: Sine, weights: Path) -> None:
    """Load the SINE checkpoint, checking that every weight of the network is in it.

    Args:
        model: the network.
        weights: the checkpoint, a state dict (the mask token of DINOv2 and the head are left out).

    Raises:
        RuntimeError: if a weight of the network is missing or a shape does not fit.
    """
    stored = torch.load(str(weights), map_location="cpu", weights_only=True)
    state = stored.get("model", stored) if isinstance(stored, dict) else stored
    wanted = set(model.state_dict())
    missing = sorted(wanted - set(state))
    if missing:
        raise RuntimeError(f"weights missing from the checkpoint: {missing[:5]}")
    model.load_state_dict({name: state[name] for name in wanted}, strict=True)


def canvas(pixels: np.ndarray) -> torch.Tensor:
    """Normalise a squashed picture and pad it to the canvas.

    Args:
        pixels: uint8 ``(IMAGE, IMAGE, 3)``.

    Returns:
        float32 ``(1, 3, PAD, PAD)``, the picture at the top left.
    """
    scaled = torch.from_numpy(np.array(pixels)).float().permute(2, 0, 1) / 255.0
    normal = (scaled - torch.tensor(MEAN).view(3, 1, 1)) / torch.tensor(STD).view(3, 1, 1)
    side = int(normal.shape[-1])
    return F.pad(normal, (0, PAD - side, 0, PAD - side))[None]


def mask_canvas(mask: np.ndarray) -> torch.Tensor:
    """Pad a squashed mask to the canvas.

    Args:
        mask: bool ``(IMAGE, IMAGE)``.

    Returns:
        float32 ``(1, PAD, PAD)`` of 0 and 1.
    """
    values = torch.from_numpy(np.array(mask)).float()
    side = int(values.shape[-1])
    return F.pad(values, (0, PAD - side, 0, PAD - side))[None]


def encode(model: Sine, pixels: np.ndarray) -> torch.Tensor:
    """Encode one picture.

    Args:
        model: the network.
        pixels: uint8 ``(IMAGE, IMAGE, 3)``.

    Returns:
        ``(1, C, PAD / 14, PAD / 14)``.
    """
    device = next(model.parameters()).device
    out: torch.Tensor = model.image_encoder(canvas(pixels).to(device))
    return out


def class_probability(
    model: Sine, examples: list[tuple[torch.Tensor, np.ndarray]], query: torch.Tensor, side: int
) -> np.ndarray:
    """Give the probability of one class at every pixel of a new image (SINE's semantic inference).

    The instance masks are stretched to the canvas, cut to the picture and weighted by the probability of the
    class of their query; the sum can pass 1 where masks overlap and is left to the caller to clip.

    Args:
        model: the network.
        examples: ``[(features (1, C, h, w), mask bool (side, side))]``, one per example of the class.
        query: the features of the new image.
        side: the side of the squashed picture.

    Returns:
        float32 ``(side, side)``.
    """
    device = query.device
    features = torch.cat([feature for feature, _ in examples], dim=0)
    masks = torch.stack([mask_canvas(mask) for _, mask in examples]).to(device)
    logits, ins_masks = model.transformer_decoder(features, query, masks)
    weights = F.softmax(logits[0], dim=-1)[:, :-1]  # nq, 1
    total = torch.zeros((side, side), device=device)
    for start in range(0, int(ins_masks.shape[1]), QUERY_CHUNK):
        chunk = ins_masks[:, start : start + QUERY_CHUNK]
        stretched = F.interpolate(chunk, size=(PAD, PAD), mode="bilinear", align_corners=False)
        stretched = stretched[0, :, :side, :side]
        total += torch.einsum("q,qhw->hw", weights[start : start + QUERY_CHUNK, 0], stretched.sigmoid())
    result: np.ndarray = total.float().cpu().numpy()
    return result
