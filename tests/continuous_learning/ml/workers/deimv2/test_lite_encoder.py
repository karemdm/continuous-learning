import torch
from deimv2 import lite_encoder


def test_one_level_becomes_two_maps_of_the_hidden_width():
    encoder = lite_encoder.LiteEncoder(in_channels=[32], feat_strides=[16], hidden_dim=16).eval()
    out = encoder([torch.randn(1, 32, 8, 8)])
    assert [item.shape for item in out] == [(1, 16, 8, 8), (1, 16, 4, 4)]
