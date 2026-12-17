"""LoRA for the fine-tuning worker: low-rank updates of the attention layers of a timm vision transformer.

Every pretrained weight stays frozen; the ``qkv`` and ``proj`` layers of every block get a trained update
(``LoraLinear``) whose ``up`` starts at zero, so the network starts exactly as the pretrained one. After the
training ``merge_lora`` folds the updates into plain layers, so the state dict is the plain timm one
(prediction and export need no LoRA code). No dependency beyond torch.
"""

from typing import Any

import torch

LORA_ALPHA = (
    16.0  # the update is scaled by alpha / rank, so a larger rank does not need another learning rate
)
LORA_LAYERS = ("qkv", "proj")  # the linear layers of the attention of a timm ViT block
FINAL_NORMS = ("norm", "fc_norm")


class LoraLinear(torch.nn.Module):  # type: ignore[misc,unused-ignore]  # torch is Any where it is not installed
    """A frozen linear layer plus a trained low-rank update (LoRA): ``base(x) + scale * up(down(x))``.

    ``up`` starts at zero, so the network starts exactly as the pretrained one. ``merged`` folds the update
    into a plain ``torch.nn.Linear``, so the saved weights load into the timm network as it is (prediction
    and export need no LoRA code).

    Args:
        base: the pretrained layer (frozen).
        rank: the rank of the update.
    """

    def __init__(self, base: Any, rank: int) -> None:
        super().__init__()
        self.base = base
        self.rank = rank
        self.scale = LORA_ALPHA / rank
        self.down = torch.nn.Linear(base.in_features, rank, bias=False)
        self.up = torch.nn.Linear(rank, base.out_features, bias=False)
        torch.nn.init.kaiming_uniform_(self.down.weight, a=5**0.5)
        torch.nn.init.zeros_(self.up.weight)
        for param in self.base.parameters():
            param.requires_grad = False

    def forward(self, values: Any) -> Any:
        """Apply the layer.

        Args:
            values: the input.

        Returns:
            The output of the base layer plus the low-rank update.
        """
        return self.base(values) + self.up(self.down(values)) * self.scale

    def merged(self) -> Any:
        """Fold the update into a plain linear layer.

        Returns:
            A ``torch.nn.Linear`` with the same output as this layer.
        """
        layer = torch.nn.Linear(
            self.base.in_features, self.base.out_features, bias=self.base.bias is not None
        )
        with torch.no_grad():
            layer.weight.copy_(self.base.weight + self.scale * (self.up.weight @ self.down.weight))
            if self.base.bias is not None:
                layer.bias.copy_(self.base.bias)
        return layer.to(self.base.weight.device)


def add_lora(model: Any, rank: int, device: str, name: str) -> list[str]:
    """Freeze the network and give the attention layers of every block a trained low-rank update.

    Args:
        model: the model (a timm ViT: ``blocks[i].attn.qkv`` and ``.proj``).
        rank: the rank of the updates.
        device: where the updates live.
        name: the timm name of the network (said when it is not a vision transformer).

    Returns:
        The names of the trained parameters: the updates, the head and the final norm.

    Raises:
        ValueError: if the network has no attention blocks.
    """
    blocks = list(model.blocks) if hasattr(model, "blocks") else []
    if not blocks:
        raise ValueError(f"LoRA needs a vision transformer, not {name}")
    for param in model.parameters():
        param.requires_grad = False
    for block in blocks:
        for name in LORA_LAYERS:
            setattr(block.attn, name, LoraLinear(getattr(block.attn, name), rank).to(device))
    for param in model.get_classifier().parameters():
        param.requires_grad = True
    for name in FINAL_NORMS:
        layer = getattr(model, name, None)
        if isinstance(layer, torch.nn.Module):
            for param in layer.parameters():
                param.requires_grad = True
    return [name for name, param in model.named_parameters() if param.requires_grad]


def merge_lora(model: Any) -> None:
    """Fold every LoRA update into its layer, so the state dict is the plain timm one.

    Args:
        model: the model.
    """
    for block in list(getattr(model, "blocks", [])):
        attention = getattr(block, "attn", None)  # a CNN (EfficientNet) has blocks without attention
        for name in LORA_LAYERS:
            layer = getattr(attention, name, None)
            if isinstance(layer, LoraLinear):
                setattr(attention, name, layer.merged())
