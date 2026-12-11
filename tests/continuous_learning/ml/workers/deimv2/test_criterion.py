import torch
from deimv2 import criterion, decoder, matcher


def test_the_loss_of_a_training_pass_is_finite_and_has_a_term_for_each_loss():
    net = decoder.DEIMTransformer(
        num_classes=3,
        hidden_dim=32,
        num_queries=20,
        feat_channels=[32, 32],
        feat_strides=[16, 32],
        num_levels=2,
        num_points=[2, 2],
        num_layers=2,
        dim_feedforward=64,
        activation="silu",
        num_denoising=10,
        mlp_act="silu",
        share_bbox_head=True,
        use_gateway=False,
    ).train()
    targets = [{"labels": torch.tensor([1]), "boxes": torch.tensor([[0.5, 0.5, 0.3, 0.3]])}]
    out = net([torch.randn(1, 32, 8, 8), torch.randn(1, 32, 4, 4)], targets)
    match = matcher.HungarianMatcher({"cost_class": 2, "cost_bbox": 5, "cost_giou": 2}, use_focal_loss=True)
    weights = {"loss_mal": 1, "loss_bbox": 5, "loss_giou": 2, "loss_fgl": 0.15, "loss_ddf": 1.5}
    loss = criterion.DEIMCriterion(
        match,
        weights,
        ["mal", "boxes", "local"],
        alpha=0.75,
        gamma=1.5,
        num_classes=3,
        reg_max=32,
    )(out, targets)
    assert {"loss_mal", "loss_bbox", "loss_giou", "loss_fgl"} <= set(loss)
    total = sum(loss.values())
    assert torch.isfinite(total)
    total.backward()
