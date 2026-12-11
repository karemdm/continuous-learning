import torch
from deimv2 import box_ops


def test_centre_and_corner_boxes_convert_both_ways():
    centres = torch.tensor([[0.5, 0.5, 0.2, 0.4]])
    corners = box_ops.box_cxcywh_to_xyxy(centres)
    assert torch.allclose(corners, torch.tensor([[0.4, 0.3, 0.6, 0.7]]))
    assert torch.allclose(box_ops.box_xyxy_to_cxcywh(corners), centres)


def test_the_iou_of_a_box_with_itself_is_one_and_of_apart_boxes_zero():
    a = torch.tensor([[0.0, 0.0, 1.0, 1.0]])
    b = torch.tensor([[2.0, 2.0, 3.0, 3.0]])
    assert torch.allclose(box_ops.box_iou(a, a)[0], torch.ones(1, 1))
    assert box_ops.box_iou(a, b)[0].item() == 0.0
    assert box_ops.generalized_box_iou(a, b).item() < 0.0
