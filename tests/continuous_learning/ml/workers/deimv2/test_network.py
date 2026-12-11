import torch
from deimv2 import network


class Stage(torch.nn.Module):
    def forward(self, x, targets=None):
        return x + 1


def test_the_network_runs_backbone_encoder_and_decoder_in_order():
    net = network.DEIM(Stage(), Stage(), Stage())
    assert net(torch.zeros(1)).item() == 3.0
    assert net.deploy() is net
