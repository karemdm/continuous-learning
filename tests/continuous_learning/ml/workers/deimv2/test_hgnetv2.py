import pytest
import torch
from deimv2 import hgnetv2


@pytest.mark.parametrize(("name", "returned", "strides"), [("Atto", [2], [16]), ("B0", [2, 3], [16, 32])])
def test_the_backbone_gives_the_levels_asked_for(name, returned, strides):
    net = hgnetv2.HGNetv2(name, use_lab=True, return_idx=returned, freeze_at=-1, freeze_norm=False)
    out = net(torch.randn(1, 3, 64, 64))
    assert [64 // item.shape[-1] for item in out] == strides


def test_freezing_the_norm_replaces_its_batch_norms():
    net = hgnetv2.HGNetv2("Atto", return_idx=[2], freeze_norm=True, freeze_at=0)
    assert not any(isinstance(m, torch.nn.BatchNorm2d) for m in net.modules())
    assert not any(p.requires_grad for p in net.stem.parameters())
