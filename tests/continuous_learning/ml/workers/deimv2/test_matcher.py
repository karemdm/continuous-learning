import torch
from deimv2 import matcher


def outputs():
    return {"pred_logits": torch.randn(2, 10, 3), "pred_boxes": torch.rand(2, 10, 4) * 0.5 + 0.25}


def test_every_box_gets_one_distinct_query():
    targets = [
        {"labels": torch.tensor([0, 2]), "boxes": torch.tensor([[0.5, 0.5, 0.2, 0.2], [0.3, 0.3, 0.1, 0.1]])},
        {"labels": torch.tensor([1]), "boxes": torch.tensor([[0.6, 0.6, 0.3, 0.3]])},
    ]
    match = matcher.HungarianMatcher({"cost_class": 2, "cost_bbox": 5, "cost_giou": 2}, use_focal_loss=True)
    indices = match(outputs(), targets)["indices"]
    assert [len(rows) for rows, _ in indices] == [2, 1]
    assert len(set(indices[0][0].tolist())) == 2


def test_an_image_with_no_box_matches_nothing():
    targets = [{"labels": torch.zeros(0, dtype=torch.long), "boxes": torch.zeros(0, 4)}] * 2
    match = matcher.HungarianMatcher({"cost_class": 2, "cost_bbox": 5, "cost_giou": 2}, use_focal_loss=True)
    assert all(len(rows) == 0 for rows, _ in match(outputs(), targets)["indices"])
