import torch
from deimv2 import common


def test_a_frozen_batch_norm_uses_its_fixed_statistics_and_the_loader_fills_them():
    norm = common.FrozenBatchNorm2d(3)
    x = torch.randn(2, 3, 4, 4)
    assert torch.allclose(norm(x), x / (1 + norm.eps) ** 0.5, atol=1e-6)  # the statistics start neutral
    norm.load_state_dict(
        {
            "weight": torch.full((3,), 2.0),
            "bias": torch.zeros(3),
            "running_mean": torch.zeros(3),
            "running_var": torch.ones(3),
            "num_batches_tracked": torch.tensor(1),
        }
    )
    assert torch.allclose(norm(x), 2 * x / (1 + norm.eps) ** 0.5, atol=1e-6)
    replaced = common.freeze_batch_norm2d(torch.nn.Sequential(torch.nn.BatchNorm2d(3)))
    assert isinstance(replaced[0], common.FrozenBatchNorm2d)


def test_a_conv_norm_layer_keeps_the_size_with_a_stride_of_one():
    layer = common.ConvNormLayer(3, 8, 3, 1, act="silu")
    assert layer(torch.randn(1, 3, 8, 8)).shape == (1, 8, 8, 8)
    assert isinstance(common.get_activation("relu"), torch.nn.ReLU)
