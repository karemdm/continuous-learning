import torch
from deimv2 import utils


def test_the_inverse_sigmoid_undoes_the_sigmoid():
    x = torch.tensor([0.1, 0.5, 0.9])
    assert torch.allclose(torch.sigmoid(utils.inverse_sigmoid(x)), x, atol=1e-4)


def test_the_bias_of_a_head_starts_at_the_prior_probability():
    assert abs(torch.sigmoid(torch.tensor(utils.bias_init_with_prob(0.01))).item() - 0.01) < 1e-6


def test_activations_are_found_by_name():
    assert isinstance(utils.get_activation("silu"), torch.nn.SiLU)
    assert isinstance(utils.get_activation("gelu"), torch.nn.GELU)
