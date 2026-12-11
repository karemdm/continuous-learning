import torch
from deimv2 import decoder


def small(num_denoising=0):
    return decoder.DEIMTransformer(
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
        num_denoising=num_denoising,
        mlp_act="silu",
        share_bbox_head=True,
        use_gateway=False,
    )


def feats():
    return [torch.randn(1, 32, 8, 8), torch.randn(1, 32, 4, 4)]


def test_evaluation_gives_logits_and_boxes_for_every_query():
    out = small().eval()(feats())
    assert out["pred_logits"].shape == (1, 20, 3) and out["pred_boxes"].shape == (1, 20, 4)
    assert float(out["pred_boxes"].min()) >= 0.0 and float(out["pred_boxes"].max()) <= 1.0


def test_training_adds_the_auxiliary_and_denoising_outputs():
    targets = [{"labels": torch.tensor([1]), "boxes": torch.tensor([[0.5, 0.5, 0.3, 0.3]])}]
    out = small(num_denoising=10).train()(feats(), targets)
    assert {"aux_outputs", "pre_outputs", "enc_aux_outputs", "dn_outputs", "dn_meta"} <= set(out)
