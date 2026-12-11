"""SANSA on a frozen SAM 2, for the worker of ``sem-matching-sansa`` (torch + sam2).

SANSA (Cuttano et al., NeurIPS 2025, https://github.com/ClaudiaCuttano/SANSA, MIT) adds small AdaptFormer
adapters to the last two stages of the Hiera image encoder of SAM 2 Large, so that its features carry the
meaning of a region, and then uses the memory of SAM 2 as if the example images and the new image were the
frames of a video: every example image with its mask becomes a memory frame, and the new image is the last
frame, segmented from that memory. Nothing is trained here: the adapters are the released ``universal``
checkpoint.

The network is the ``sam2`` package (Apache-2.0) built from its SAM 2 (not 2.1) Large configuration with the
three changes of SANSA (no object score head, no fixed no-object pointer); this module adds the adapters to
the Hiera blocks and follows the inference of SANSA (``models/sansa/sansa.py`` and its
``models/sam2/modeling/sam2_base.py`` at commit ``f562b5642940e08a57e3da2608b804b99af3763b``): the example
frames use their mask as the output, the memory of the new frame holds the first example at position 0 and
the following ones after it, and the object pointers carry no temporal encoding. No code is run from the
checkpoints.

Images are squashed to ``LOAD`` pixels (bilinear), normalised and stretched to the ``IMAGE`` pixels of SAM 2;
masks follow with a bilinear stretch read above zero, as in SANSA. ``tiny`` builds a small network with random
weights (the tiny SAM 2 at 256 px), for the tests.

The adapter code is a port of ``models/sansa/adapter.py`` of SANSA, under its licence:

    MIT License. Copyright (c) 2025 ClaudiaCuttano. Permission is hereby granted, free of charge, to any
    person obtaining a copy of this software and associated documentation files (the "Software"), to
    deal in the Software without restriction, including without limitation the rights to use, copy,
    modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
    persons to whom the Software is furnished to do so, subject to the following conditions: The above
    copyright notice and this permission notice shall be included in all copies or substantial portions
    of the Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,
    INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
    NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES
    OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
    CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
"""

import importlib
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

LOAD = 640  # the side an image is squashed to before the network, as in the training of SANSA
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
CONFIG = "configs/sam2/sam2_hiera_l.yaml"  # SAM 2 Large: the network the adapters were trained on
TINY_CONFIG = "configs/sam2/sam2_hiera_t.yaml"
TINY_IMAGE = 256
SANSA_OVERRIDES = (
    "++model.pred_obj_scores=false",
    "++model.pred_obj_scores_mlp=false",
    "++model.fixed_no_obj_ptr=false",
)
ADAPTED_STAGES = (2, 3)  # the stages of Hiera (from 0) whose blocks get an adapter
CHANNEL_FACTOR = 0.8  # the bottleneck of an adapter as a share of its input width (the universal model)
ADAPTER_SCALE = 0.1
MASK_SCALE, MASK_BIAS = 20.0, -10.0  # a binary mask as logits, as SAM 2 does
SAM_PREFIX = "sam."  # the SANSA checkpoint keeps SAM 2 under this name


class Adapter(nn.Module):  # type: ignore[misc,unused-ignore]
    """AdaptFormer: layer norm, a linear bottleneck, ReLU, back up, scaled (port of SANSA's ``Adapter``).

    Args:
        width: the width of the features.
        bottleneck: the width of the bottleneck.
    """

    def __init__(self, width: int, bottleneck: int) -> None:
        super().__init__()
        self.adapter_layer_norm_before = nn.LayerNorm(width)
        self.down_proj = nn.Linear(width, bottleneck)
        self.non_linear_func = nn.ReLU()
        self.up_proj = nn.Linear(bottleneck, width)
        self.scale = ADAPTER_SCALE

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Give the update of the adapter.

        Args:
            x: ``(..., width)``.

        Returns:
            The same shape.
        """
        hidden = self.non_linear_func(self.down_proj(self.adapter_layer_norm_before(x)))
        out: torch.Tensor = self.up_proj(hidden) * self.scale
        return out


def _adapted_forward(block: Any, x: torch.Tensor) -> torch.Tensor:
    """The forward of a Hiera block with its adapter added beside the MLP (SANSA's ``MultiScaleBlock``).

    Args:
        block: the ``MultiScaleBlock`` of the sam2 package, with an ``adapter``.
        x: ``(batch, height, width, channels)``.

    Returns:
        The output of the block.
    """
    do_pool = importlib.import_module("sam2.modeling.backbones.hieradet").do_pool
    windows = importlib.import_module("sam2.modeling.backbones.utils")
    window_partition, window_unpartition = windows.window_partition, windows.window_unpartition
    shortcut = x
    x = block.norm1(x)
    if block.dim != block.dim_out:
        shortcut = do_pool(block.proj(x), block.pool)
    window_size = block.window_size
    height, width = x.shape[1], x.shape[2]
    pad_hw = (height, width)
    if window_size > 0:
        x, pad_hw = window_partition(x, window_size)
    x = block.attn(x)
    if block.q_stride:
        window_size = block.window_size // block.q_stride[0]
        height, width = shortcut.shape[1:3]
        pad_h = (window_size - height % window_size) % window_size
        pad_w = (window_size - width % window_size) % window_size
        pad_hw = (height + pad_h, width + pad_w)
    if block.window_size > 0:
        x = window_unpartition(x, window_size, pad_hw, (height, width))
    x = shortcut + block.drop_path(x)
    adapted: torch.Tensor = x + block.drop_path(block.mlp(block.norm2(x))) + block.adapter(x)
    return adapted


def add_adapters(trunk: Any, stages: tuple[int, ...] = ADAPTED_STAGES, factor: float = CHANNEL_FACTOR) -> int:
    """Give the blocks of the chosen stages of a Hiera trunk an adapter, as SANSA builds them.

    A block belongs to the stage it outputs (the first block of a stage widens the features); its adapter
    works on its output width with a bottleneck of ``factor`` times its input width.

    Args:
        trunk: the ``Hiera`` of the sam2 package.
        stages: the stages, from 0.
        factor: the bottleneck as a share of the input width.

    Returns:
        How many blocks got an adapter.
    """
    ends = list(trunk.stage_ends)
    stage = 0
    count = 0
    for number, block in enumerate(trunk.blocks):
        if stage < len(ends) - 1 and number == ends[stage] + 1:
            stage += 1
        if stage in stages:
            block.adapter = Adapter(block.dim_out, int(block.dim * factor))
            block.forward = types.MethodType(_adapted_forward, block)
            count += 1
    return count


def build_model(sam_weights: Path | None, adapter_weights: Path | None, tiny: bool, device: str) -> Any:
    """Build SAM 2 with the adapters of SANSA.

    Args:
        sam_weights: the SAM 2 Large checkpoint (``sam2_hiera_large.pt``), or None with ``tiny``.
        adapter_weights: the SANSA checkpoint (``sansa_universal.pth``), or None with ``tiny``.
        tiny: build the tiny SAM 2 at 256 px with random weights (tests).
        device: the device.

    Returns:
        The network (a ``SAM2Base``) in evaluation mode.

    Raises:
        FileNotFoundError: if a weights file is needed and missing.
        RuntimeError: if a checkpoint does not fit the network.
    """
    importlib.import_module("sam2")  # registers its configuration folder with hydra
    compose = importlib.import_module("hydra").compose
    instantiate = importlib.import_module("hydra.utils").instantiate
    omegaconf = importlib.import_module("omegaconf").OmegaConf
    overrides = list(SANSA_OVERRIDES)
    if tiny:
        overrides.append(f"++model.image_size={TINY_IMAGE}")
    else:
        for path in (sam_weights, adapter_weights):
            if path is None or not path.is_file():
                raise FileNotFoundError(f"weights file not found: {path}")
    config = compose(config_name=TINY_CONFIG if tiny else CONFIG, overrides=overrides)
    omegaconf.resolve(config)
    model: Any = instantiate(config.model, _recursive_=True)
    add_adapters(model.image_encoder.trunk)
    if not tiny and sam_weights is not None and adapter_weights is not None:
        load_weights(model, sam_weights, adapter_weights)
    return model.eval().to(device)


def load_weights(model: Any, sam_weights: Path, adapter_weights: Path) -> None:
    """Load SAM 2 and the adapters, checking that every weight of the network was given.

    Args:
        model: the network of ``build_model``.
        sam_weights: the SAM 2 checkpoint (``{"model": state}``).
        adapter_weights: the SANSA checkpoint (``{"model": state}``, SAM 2 under ``sam.``).

    Raises:
        RuntimeError: if a weight of the network is missing from both files, or a shape does not fit.
    """
    state = dict(torch.load(str(sam_weights), map_location="cpu", weights_only=True)["model"])
    adapters = torch.load(str(adapter_weights), map_location="cpu", weights_only=True)["model"]
    for name, value in adapters.items():
        key = name[len(SAM_PREFIX) :] if name.startswith(SAM_PREFIX) else name
        if "adapter" in key:
            state[key] = value
    wanted = set(model.state_dict())
    missing = sorted(wanted - set(state))
    if missing:
        raise RuntimeError(f"weights missing from the checkpoints: {missing[:5]}")
    model.load_state_dict({name: state[name] for name in wanted}, strict=True)


def image_tensor(pixels: np.ndarray, side: int) -> torch.Tensor:
    """Normalise a squashed picture and stretch it to the input of SAM 2.

    Args:
        pixels: uint8 ``(LOAD, LOAD, 3)``.
        side: the input side of SAM 2.

    Returns:
        float32 ``(1, 3, side, side)``.
    """
    scaled = torch.from_numpy(np.array(pixels)).float().permute(2, 0, 1) / 255.0
    normal = (scaled - torch.tensor(MEAN).view(3, 1, 1)) / torch.tensor(STD).view(3, 1, 1)
    return F.interpolate(normal[None], (side, side), mode="bilinear", align_corners=False, antialias=True)


def mask_tensor(mask: np.ndarray, side: int) -> torch.Tensor:
    """Stretch a squashed mask to the input of SAM 2, as SANSA does (bilinear, read above zero).

    Args:
        mask: bool ``(LOAD, LOAD)``.
        side: the input side of SAM 2.

    Returns:
        float32 ``(1, 1, side, side)`` of 0 and 1.
    """
    values = torch.from_numpy(np.array(mask)).float()[None, None]
    stretched = F.interpolate(values, (side, side), mode="bilinear", align_corners=False, antialias=True)
    return (stretched > 0).float()


@dataclass
class Features:
    """The features of one image after the adapted encoder.

    Attributes:
        feats: per level, ``(HW, 1, C)`` (the last is the coarsest).
        pos: the position encodings of the levels.
        sizes: the ``(H, W)`` of the levels.
    """

    feats: list[torch.Tensor]
    pos: list[torch.Tensor]
    sizes: list[tuple[int, int]]

    def coarse(self) -> torch.Tensor:
        """Give the coarsest level as an image.

        Returns:
            ``(1, C, H, W)``.
        """
        height, width = self.sizes[-1]
        return self.feats[-1].permute(1, 2, 0).reshape(1, -1, height, width)

    def high_res(self) -> list[torch.Tensor]:
        """Give the finer levels as images, for the mask decoder.

        Returns:
            One ``(1, C, H, W)`` per finer level.
        """
        return [
            x.permute(1, 2, 0).reshape(1, -1, height, width)
            for x, (height, width) in zip(self.feats[:-1], self.sizes[:-1], strict=True)
        ]


def encode(model: Any, pixels: np.ndarray) -> Features:
    """Run the adapted image encoder of SAM 2 on one picture.

    Args:
        model: the network.
        pixels: uint8 ``(LOAD, LOAD, 3)``.

    Returns:
        The features of the picture.
    """
    device = next(model.parameters()).device
    batch = image_tensor(pixels, int(model.image_size)).to(device)
    trunk = model.image_encoder.trunk(batch)
    feats, pos = model.image_encoder.neck(trunk)
    scalp = int(model.image_encoder.scalp)
    if scalp > 0:
        feats, pos = feats[:-scalp], pos[:-scalp]
    feats[0] = model.sam_mask_decoder.conv_s0(feats[0])
    feats[1] = model.sam_mask_decoder.conv_s1(feats[1])
    levels = int(model.num_feature_levels)
    feats, pos = feats[-levels:], pos[-levels:]
    sizes = [(int(x.shape[-2]), int(x.shape[-1])) for x in pos]
    return Features(
        [x.flatten(2).permute(2, 0, 1) for x in feats], [x.flatten(2).permute(2, 0, 1) for x in pos], sizes
    )


def memory_of_example(model: Any, features: Features, mask: np.ndarray) -> dict[str, Any]:
    """Turn one example image and its mask into a memory frame (SANSA's ``_use_mask_as_output``).

    Args:
        model: the network.
        features: the features of the example image.
        mask: bool ``(LOAD, LOAD)``, the region of the class.

    Returns:
        ``{maskmem_features, maskmem_pos_enc, obj_ptr}``.
    """
    side = int(model.image_size)
    device = features.feats[-1].device
    mask_in = mask_tensor(mask, side).to(device)
    logits = mask_in * MASK_SCALE + MASK_BIAS
    low = F.interpolate(
        logits, size=(side // 4, side // 4), mode="bilinear", align_corners=False, antialias=True
    )
    heads = model._forward_sam_heads(
        backbone_features=features.coarse(),
        mask_inputs=model.mask_downsample(mask_in),
        high_res_features=features.high_res(),
    )
    obj_ptr = heads[5]
    high = F.interpolate(low, size=(side, side), mode="bilinear", align_corners=False)
    scores = torch.ones((1, 1), device=device) * MASK_SCALE + MASK_BIAS
    maskmem, maskmem_pos = model._encode_new_memory(
        current_vision_feats=features.feats,
        feat_sizes=features.sizes,
        pred_masks_high_res=high,
        object_score_logits=scores,
        is_mask_from_pts=False,
    )
    return {"maskmem_features": maskmem, "maskmem_pos_enc": maskmem_pos, "obj_ptr": obj_ptr}


def conditioned(model: Any, features: Features, bank: list[dict[str, Any]]) -> torch.Tensor:
    """Condition the features of the new image on the memory of the examples (SANSA's memory read).

    The new image is frame ``len(bank)``: the first example has temporal position 0 and the following ones,
    up to the memory size of SAM 2, take the positions of the frames just before the new one; the object
    pointer of the first example comes first and the others follow, with no temporal encoding.

    Args:
        model: the network.
        features: the features of the new image.
        bank: the memory frames of the examples, in order (at least one).

    Returns:
        ``(1, C, H, W)``, the coarsest features of the new image with the memory.
    """
    frame = len(bank)
    channels = int(model.hidden_dim)
    height, width = features.sizes[-1]
    memories: list[tuple[int, dict[str, Any]]] = [(0, bank[0])]
    for position in range(1, int(model.num_maskmem)):
        previous = frame - (int(model.num_maskmem) - position)
        if previous > 0:
            memories.append((position, bank[previous]))
    memory, memory_pos = [], []
    for position, entry in memories:
        memory.append(entry["maskmem_features"].flatten(2).permute(2, 0, 1))
        encoding = entry["maskmem_pos_enc"][-1].flatten(2).permute(2, 0, 1)
        memory_pos.append(encoding + model.maskmem_tpos_enc[int(model.num_maskmem) - position - 1])
    pointers = [bank[0]["obj_ptr"]]
    most = min(frame + 1, int(model.max_obj_ptrs_in_encoder))
    for distance in range(1, most):
        earlier = frame - distance
        if earlier <= 0:
            break
        pointers.append(bank[earlier]["obj_ptr"])
    obj_ptrs = torch.stack(pointers, dim=0)
    mem_dim = int(model.mem_dim)
    obj_pos = obj_ptrs.new_zeros(len(pointers), 1, mem_dim)
    if mem_dim < channels:
        split = channels // mem_dim
        obj_ptrs = obj_ptrs.reshape(-1, 1, split, mem_dim).permute(0, 2, 1, 3).flatten(0, 1)
        obj_pos = obj_pos.repeat_interleave(split, dim=0)
    memory.append(obj_ptrs)
    memory_pos.append(obj_pos)
    fused = model.memory_attention(
        curr=features.feats[-1:],
        curr_pos=features.pos[-1:],
        memory=torch.cat(memory, dim=0),
        memory_pos=torch.cat(memory_pos, dim=0),
        num_obj_ptr_tokens=int(obj_ptrs.shape[0]),
    )
    out: torch.Tensor = fused.permute(1, 2, 0).reshape(1, channels, height, width)
    return out


def segment(model: Any, features: Features, bank: list[dict[str, Any]]) -> torch.Tensor:
    """Give the mask logits of the class on the new image.

    Args:
        model: the network.
        features: the features of the new image.
        bank: the memory frames of the examples of the class.

    Returns:
        float32 ``(side // 4, side // 4)`` logits (``side`` the input of SAM 2), the mask with the best
        predicted IoU of the three SAM 2 gives.
    """
    heads = model._forward_sam_heads(
        backbone_features=conditioned(model, features, bank),
        high_res_features=features.high_res(),
        multimask_output=True,
    )
    logits: torch.Tensor = heads[3][0, 0].float()
    return logits


def probability(logits: torch.Tensor, side: int) -> np.ndarray:
    """Turn mask logits into the probability of the class at ``side`` x ``side`` (SANSA stretches the logits).

    Args:
        logits: ``(h, w)``.
        side: the side of the output.

    Returns:
        float32 ``(side, side)`` in 0 to 1.
    """
    stretched = F.interpolate(logits[None, None], (side, side), mode="bilinear", align_corners=False)[0, 0]
    result: np.ndarray = torch.sigmoid(stretched).cpu().numpy().astype(np.float32)
    return result
