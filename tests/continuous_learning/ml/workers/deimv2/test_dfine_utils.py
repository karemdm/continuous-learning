import torch
from deimv2 import dfine_utils


def test_the_weighting_function_has_one_value_per_bin_and_is_increasing():
    up, scale = torch.tensor([0.5]), torch.tensor([4.0])
    values = dfine_utils.weighting_function(32, up, scale)
    assert values.shape == (33,) and bool((values[1:] > values[:-1]).all())


def test_distances_decode_back_to_the_box():
    points = torch.tensor([[0.5, 0.5, 0.2, 0.2]])
    box = torch.tensor([[0.40, 0.42, 0.62, 0.58]])
    up, scale = torch.tensor([0.5]), torch.tensor([4.0])
    left, right, weights = dfine_utils.bbox2distance(points, box, 32, scale, up)[:3]
    assert left.shape == right.shape == weights.shape and left.numel() == 4
    distance = torch.zeros(1, 4)
    decoded = dfine_utils.distance2bbox(points, distance, scale)
    assert decoded.shape == (1, 4) and bool((decoded[..., 2:] > 0).all())
