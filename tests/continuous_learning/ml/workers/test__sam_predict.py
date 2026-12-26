"""Tests of the decoding the SAM adapters share."""

import contextlib

import numpy as np
import pytest

from continuous_learning.ml.workers import _sam_predict


class Torch:
    """Stands for ``torch``: only ``inference_mode``."""

    @staticmethod
    def inference_mode():
        return contextlib.nullcontext()


class Predictor:
    """A predictor that keeps the prompt it was given and gives two masks."""

    def __init__(self) -> None:
        self.asked: dict = {}

    def predict(self, **prompt):
        self.asked = prompt
        return np.asarray([[[0.0, 2.0]], [[1.0, 0.0]]]), [0.5, 0.25], None


def test_a_prompt_without_points_gives_none_and_the_masks_come_back_as_booleans():
    predictor = Predictor()
    box = np.asarray([0, 0, 1, 1], dtype=np.float32)
    masks, scores = _sam_predict.predict_masks(
        Torch(), predictor, np.zeros((0, 2)), np.zeros(0), box, multimask=True
    )
    assert predictor.asked["point_coords"] is None and predictor.asked["point_labels"] is None
    assert predictor.asked["multimask_output"] is True and predictor.asked["box"] is box
    assert masks.tolist() == [[[False, True]], [[True, False]]] and scores.dtype == np.float32


def test_logits_over_the_padded_square_are_cropped_to_the_image_and_keep_the_low_resolution():
    torch = pytest.importorskip("torch")
    low = torch.zeros((1, 3, _sam_predict.LOW_RES, _sam_predict.LOW_RES))
    low[..., : _sam_predict.LOW_RES // 2, :] = 1.0  # the image covers the top half of the square
    over = _sam_predict.over_image(low, (_sam_predict.SIZE // 2, _sam_predict.SIZE))
    assert tuple(over.shape) == (1, 3, _sam_predict.LOW_RES, _sam_predict.LOW_RES)
    assert float(over[..., :-1, :].min()) == 1.0  # only the last row blends with the padding
