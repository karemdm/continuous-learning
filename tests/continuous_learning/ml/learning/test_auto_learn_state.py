from continuous_learning.ml.learning.auto_learn_state import (
    MIN_BOX_SUPPORT,
    MIN_SUPPORT,
    AutoState,
    below_min,
)
from continuous_learning.ml.learning.state import LearnState
from continuous_learning.projects.project_models import ANOMALY, CLASSIFICATION, DETECTION


def learn(support: int, can_learn: bool = True, reason: str | None = None) -> LearnState:
    """A learn state with ``support`` examples."""
    return LearnState(support, {}, 0, can_learn, None, 0, reason=reason)


def test_a_type_that_cannot_learn_is_always_below_the_minimum():
    assert below_min(CLASSIFICATION, learn(MIN_SUPPORT * 10, can_learn=False))


def test_classes_need_min_support_examples():
    assert below_min(CLASSIFICATION, learn(MIN_SUPPORT - 1))
    assert not below_min(CLASSIFICATION, learn(MIN_SUPPORT))


def test_boxes_need_min_box_support_images():
    assert below_min(DETECTION, learn(MIN_BOX_SUPPORT - 1))
    assert not below_min(DETECTION, learn(MIN_BOX_SUPPORT))


def test_the_anomaly_type_is_below_while_its_learn_state_gives_a_reason():
    assert below_min(ANOMALY, learn(100, reason="not_enough_normal"))
    assert not below_min(ANOMALY, learn(0))


def test_a_state_starts_with_no_count_and_no_version():
    state = AutoState(True, 20, "counting")
    assert (state.count, state.since, state.reason) == (0, None, None)
