import pytest
from pydantic import ValidationError

from continuous_learning.web.api.schemas import TYPE_PATH, IdsOut, Strict


class Body(Strict):
    count: int


def test_a_strict_body_refuses_an_unknown_field_and_a_number_given_as_text():
    assert Body(count=5).count == 5
    with pytest.raises(ValidationError):
        Body(count=5, other=1)
    with pytest.raises(ValidationError):
        Body(count="5")


def test_the_type_path_and_the_ids_answer():
    assert TYPE_PATH == "/projects/{project_id}/types/{annotation_type}"
    assert IdsOut(ids=["a", "b"]).ids == ["a", "b"]
