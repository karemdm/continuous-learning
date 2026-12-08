import pytest
from pydantic import ValidationError

from continuous_learning.web.api.models.learn_schemas import LearnIn


def test_a_learning_has_defaults_and_refuses_an_unknown_head():
    body = LearnIn()
    assert body.head == "auto" and body.symmetries == 4 and not body.no_orientation
    with pytest.raises(ValidationError):
        LearnIn(head="mystery")
    with pytest.raises(ValidationError):
        LearnIn(symmetries=5)
