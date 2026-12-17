"""The class heads of RF-DETR: the pretrained rows each class starts from and the checkpoint layout."""

import sys
from pathlib import Path

import numpy as np
import pytest

from continuous_learning.ml.core.runner import RUN_SCRIPT

sys.path.insert(0, str(Path(RUN_SCRIPT).parent))
try:
    import _rfdetr_heads
finally:
    sys.path.remove(str(Path(RUN_SCRIPT).parent))


def test_a_parameter_finds_its_tensor_in_the_layout_of_the_authors():
    checkpoint = {
        "class_embed.weight": 1,
        "transformer.enc_out_class_embed.0.weight": 2,
        "a.x.w": 3,
        "b.x.w": 4,
    }
    assert _rfdetr_heads.checkpoint_name("class_embed.weight", checkpoint) == "class_embed.weight"
    found = _rfdetr_heads.checkpoint_name("model.enc_out_class_embed.0.weight", checkpoint)
    assert found == "transformer.enc_out_class_embed.0.weight"
    assert _rfdetr_heads.checkpoint_name("c.x.w", checkpoint) is None  # two candidates: none is taken
    assert _rfdetr_heads.checkpoint_name("model.missing", checkpoint) is None


def test_a_class_head_of_another_size_starts_from_the_chosen_pretrained_rows():
    torch = pytest.importorskip("torch")
    model = torch.nn.ModuleDict({"head": torch.nn.Linear(4, 3), "other": torch.nn.Linear(4, 2)})
    rows = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    checkpoint = {"head.weight": rows, "head.bias": torch.tensor([7.0, 8.0, 9.0]), "other.weight": rows}
    other = model["other"].weight.detach().clone()
    names = ["head.weight", "head.bias", "other.weight"]
    _rfdetr_heads.keep_class_rows(torch, model, checkpoint, names, [2, 0, 2])
    assert torch.equal(model["head"].weight, rows[[2, 0, 2]])
    assert model["head"].bias.tolist() == [9.0, 7.0, 9.0]
    assert torch.equal(model["other"].weight, other)  # two rows for three classes: left as it is
    model = torch.nn.ModuleDict({"head": torch.nn.Linear(3, 3)})
    before = model["head"].weight.detach().clone()
    _rfdetr_heads.keep_class_rows(torch, model, checkpoint, ["head.weight"], [0, 1, 2])  # another width
    assert torch.equal(model["head"].weight, before)


def test_the_pretrained_head_size_is_read_from_the_checkpoint():
    checkpoint = {
        "class_embed.weight": np.zeros((91, 4)),
        "transformer.enc_out_class_embed.0.bias": np.zeros(91),
    }
    assert _rfdetr_heads.head_rows(checkpoint, ["model.enc_out_class_embed.0.bias"]) == 91
    assert _rfdetr_heads.head_rows(checkpoint, ["model.missing"]) == 0


def test_the_iou_of_centre_boxes():
    boxes = np.array([[0.5, 0.5, 0.2, 0.2], [0.9, 0.9, 0.1, 0.1]], np.float32)
    truth = np.array([[0.5, 0.5, 0.2, 0.2], [0.55, 0.5, 0.2, 0.2]], np.float32)
    overlap = _rfdetr_heads.centre_iou(boxes, truth)
    assert overlap.shape == (2, 2)
    assert overlap[0].tolist() == pytest.approx([1.0, 0.03 / 0.05])
    assert overlap[1].tolist() == pytest.approx([0.0, 0.0])


def test_each_class_starts_from_the_pretrained_class_that_scores_its_boxes_highest():
    boxes = np.array([[0.2, 0.2, 0.2, 0.2], [0.7, 0.7, 0.2, 0.2], [0.5, 0.5, 0.9, 0.9]], np.float32)
    scores = np.array([[0.1, 0.9, 0.0, 0.2], [0.0, 0.1, 0.1, 0.8], [0.9, 0.9, 0.9, 0.9]], np.float32)
    truth = np.array([[0.21, 0.2, 0.2, 0.2], [0.7, 0.69, 0.2, 0.2]], np.float32)
    rows = _rfdetr_heads.pick_rows([(scores, boxes)], [(truth, np.array([0, 1]))], classes=3, sources=4)
    assert rows == [1, 3, 2]  # class 2 has no box: the first rows, as the authors do
    far = np.array([[0.9, 0.1, 0.05, 0.05]], np.float32)  # no query covers it: no vote
    assert _rfdetr_heads.pick_rows([(scores, boxes)], [(far, np.array([0]))], classes=1, sources=4) == [0]
    empty = (np.zeros((0, 4), np.float32), np.zeros(0, np.int64))
    assert _rfdetr_heads.pick_rows([(scores, boxes)], [empty], classes=5, sources=4) == [0, 1, 2, 3, 0]
