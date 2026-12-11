import torch
from deimv2 import deim_utils


def test_the_rms_norm_gives_a_unit_root_mean_square():
    out = deim_utils.RMSNorm(8)(torch.randn(2, 5, 8) * 3)
    assert torch.allclose(out.pow(2).mean(-1).sqrt(), torch.ones(2, 5), atol=1e-2)


def test_the_blocks_keep_the_width_of_the_queries():
    x = torch.randn(2, 5, 16)
    assert deim_utils.SwiGLUFFN(16, 32, 16)(x).shape == x.shape
    assert deim_utils.MLP(16, 16, 4, 3)(x).shape == (2, 5, 4)
    gate = deim_utils.Gate(16)
    assert gate(x, torch.randn(2, 5, 16)).shape == x.shape
