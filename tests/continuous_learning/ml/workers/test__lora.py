"""LoRA of the fine-tuning worker: the update starts at zero, trains alone and folds into a plain layer."""

import importlib.util
import sys

import pytest

from continuous_learning.ml.core.runner import RUN_SCRIPT

torch = pytest.importorskip("torch")

WORKERS = RUN_SCRIPT.parent


def load_lora():
    """Import the module the way run.py does: its neighbours are on the path."""
    sys.path.insert(0, str(WORKERS))
    try:
        spec = importlib.util.spec_from_file_location("lora_under_test", WORKERS / "_lora.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(WORKERS))
    return module


lora = load_lora()


class Attention(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = torch.nn.Linear(4, 12)
        self.proj = torch.nn.Linear(4, 4)


class Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = Attention()


class TinyVit(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = torch.nn.ModuleList([Block(), Block()])
        self.norm = torch.nn.LayerNorm(4)
        self.head = torch.nn.Linear(4, 2)

    def get_classifier(self):
        return self.head


def test_a_lora_layer_starts_as_its_base_and_merges_into_a_plain_layer_with_the_same_output():
    torch.manual_seed(0)
    base = torch.nn.Linear(4, 3)
    layer = lora.LoraLinear(base, 2)
    values = torch.randn(5, 4)
    assert torch.allclose(layer(values), base(values))
    with torch.no_grad():
        layer.up.weight.fill_(0.5)
    merged = layer.merged()
    assert isinstance(merged, torch.nn.Linear) and not isinstance(merged, lora.LoraLinear)
    assert torch.allclose(merged(values), layer(values), atol=1e-5)
    assert not any(param.requires_grad for param in base.parameters())


def test_add_lora_trains_only_the_updates_the_head_and_the_final_norm_then_merge_folds_them():
    model = TinyVit()
    trained = lora.add_lora(model, 2, "cpu", "vit_tiny")
    assert all(
        name.endswith(("down.weight", "up.weight")) or name.startswith(("head.", "norm.")) for name in trained
    )
    assert isinstance(model.blocks[0].attn.qkv, lora.LoraLinear)
    lora.merge_lora(model)
    assert all(
        type(getattr(block.attn, name)) is torch.nn.Linear
        for block in model.blocks
        for name in lora.LORA_LAYERS
    )


def test_lora_needs_a_vision_transformer():
    with pytest.raises(ValueError, match="not resnet18"):
        lora.add_lora(torch.nn.Linear(2, 2), 2, "cpu", "resnet18")
