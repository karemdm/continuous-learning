"""The prompts and the window scoring of the WinCLIP worker."""

import numpy as np
import pytest

from continuous_learning.ml.workers import _winclip


def test_prompts_cross_the_states_with_the_templates_and_name_the_object():
    normal, abnormal = _winclip.prompts("bottle")
    assert len(normal) == len(_winclip.NORMAL_STATES) * len(_winclip.TEMPLATES)
    assert len(abnormal) == len(_winclip.ABNORMAL_STATES) * len(_winclip.TEMPLATES)
    assert "a photo of the flawless bottle." in normal and "a photo of a bottle with defect." in abnormal
    assert not set(normal) & set(abnormal)


def test_the_abnormal_probability_is_a_softmax_with_the_temperature_of_clip():
    similarities = np.array([[0.3, 0.3], [0.2, 0.3], [0.3, 0.2]], dtype=np.float32)
    probability = _winclip.abnormal_probability(similarities)
    assert probability[0] == pytest.approx(0.5)
    assert probability[1] > 0.7 > 0.3 > probability[2] and probability.dtype == np.float32


def test_windows_cover_the_grid_at_stride_one():
    indices = _winclip.window_indices(4, 2)
    assert indices.shape == (9, 4)
    assert indices[0].tolist() == [0, 1, 4, 5] and indices[-1].tolist() == [10, 11, 14, 15]
    assert _winclip.window_indices(4, 4).tolist() == [list(range(16))]
    with pytest.raises(ValueError):
        _winclip.window_indices(3, 4)


def test_a_patch_is_the_harmonic_mean_of_its_windows():
    scores = np.arange(1, 10, dtype=np.float32)  # 3 x 3 windows of 2 x 2 on a grid of 4
    heat = _winclip.patch_scores(scores, 4, 2)
    assert heat.shape == (4, 4) and heat[0, 0] == pytest.approx(1.0)  # only the first window holds it
    assert heat[1, 1] == pytest.approx(4 / (1 / 1 + 1 / 2 + 1 / 4 + 1 / 5))
    average = _winclip.mean_patch_scores(scores, 4, 2)
    assert average[0, 0] == pytest.approx(1.0) and average[1, 1] == pytest.approx((1 + 2 + 4 + 5) / 4)
    assert (average >= heat - 1e-6).all()  # the harmonic mean never exceeds the mean


def test_one_clear_window_clears_the_patch_in_a_harmonic_mean():
    scores = np.ones(9, dtype=np.float32)
    scores[4] = 1e-9
    assert _winclip.patch_scores(scores, 4, 2)[1, 1] < 1e-3
