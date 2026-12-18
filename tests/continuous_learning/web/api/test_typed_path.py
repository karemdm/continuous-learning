import pytest
from pydantic import BaseModel, ValidationError

from continuous_learning.web.api.typed_path import OptionalTypedPath, TypedPath, clean_typed_path


class Body(BaseModel):
    path: TypedPath
    other: OptionalTypedPath = None


@pytest.mark.parametrize(
    ("typed", "clean"),
    [
        ('"C:\\data\\photos"', "C:\\data\\photos"),
        ("  '/data/photos'  ", "/data/photos"),
        ('" C:\\data "\r\n', "C:\\data"),
        ('C:\\data\\"odd"\\x', 'C:\\data\\"odd"\\x'),  # quotes inside the path stay
        ('"C:\\data', '"C:\\data'),  # one quote alone is not a pair
        ("/data/photos", "/data/photos"),
    ],
)
def test_the_spaces_and_the_quotes_around_a_typed_path_go(typed, clean):
    assert clean_typed_path(typed) == clean
    assert Body(path=typed, other=typed).other == clean


def test_a_path_that_is_only_quotes_is_refused_and_other_values_are_left_to_the_model():
    with pytest.raises(ValidationError):
        Body(path='""')
    assert clean_typed_path(None) is None and Body(path="x").other is None
