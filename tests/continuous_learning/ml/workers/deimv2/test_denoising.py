import torch
from deimv2 import denoising


def test_the_denoising_group_adds_queries_for_the_boxes_of_the_batch():
    targets = [
        {"labels": torch.tensor([0, 1]), "boxes": torch.tensor([[0.5, 0.5, 0.2, 0.2], [0.3, 0.3, 0.1, 0.1]])},
        {"labels": torch.tensor([1]), "boxes": torch.tensor([[0.6, 0.6, 0.3, 0.3]])},
    ]
    embed = torch.nn.Embedding(3, 16, padding_idx=2)
    logits, boxes, mask, meta = denoising.get_contrastive_denoising_training_group(
        targets, 2, 100, embed, num_denoising=20
    )
    assert logits.shape[0] == boxes.shape[0] == 2 and logits.shape[-1] == 16 and boxes.shape[-1] == 4
    assert mask.shape[0] == mask.shape[1] == logits.shape[1] + 100
    assert "dn_num_split" in meta


def test_no_denoising_asked_gives_nothing():
    embed = torch.nn.Embedding(3, 16)
    assert denoising.get_contrastive_denoising_training_group([], 2, 100, embed, num_denoising=0) == (
        None,
        None,
        None,
        None,
    )
