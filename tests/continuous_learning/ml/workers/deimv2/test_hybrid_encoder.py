import torch
from deimv2 import hybrid_encoder


def test_the_encoder_gives_one_map_of_the_hidden_width_for_each_level():
    encoder = hybrid_encoder.HybridEncoder(
        in_channels=[32, 64],
        feat_strides=[16, 32],
        hidden_dim=16,
        use_encoder_idx=[1],
        dim_feedforward=32,
        expansion=0.34,
        depth_mult=0.5,
        version="dfine",
        csp_type="csp2",
        fuse_op="sum",
    ).eval()
    out = encoder([torch.randn(1, 32, 8, 8), torch.randn(1, 64, 4, 4)])
    assert [item.shape for item in out] == [(1, 16, 8, 8), (1, 16, 4, 4)]
