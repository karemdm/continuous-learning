import torch
from deimv2 import dfine_parts


def test_the_integral_turns_a_distribution_into_one_distance_per_side():
    integral = dfine_parts.Integral(32)
    project = torch.linspace(-1, 1, 33)
    assert integral(torch.randn(2, 5, 4 * 33), project).shape == (2, 5, 4)


def test_the_mlp_and_the_quality_estimator_keep_the_queries():
    assert dfine_parts.MLP(8, 8, 3, 2)(torch.randn(2, 5, 8)).shape == (2, 5, 3)
    lqe = dfine_parts.LQE(4, 16, 2, 32)
    scores, corners = torch.randn(2, 5, 7), torch.randn(2, 5, 4 * 33)
    assert lqe(scores, corners).shape == scores.shape


def test_the_deformable_attention_samples_each_level():
    attention = dfine_parts.MSDeformableAttention(16, 2, 2, [2, 2])
    assert attention.num_levels == 2
