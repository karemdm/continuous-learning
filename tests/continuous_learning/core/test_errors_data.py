"""Tests of core.errors_data."""

import pytest

from continuous_learning.core.errors import IMAGE_REFUSAL_CODES
from continuous_learning.core.errors_data import ImageRefused


def test_an_image_is_refused_only_with_a_refusal_code():
    code = sorted(IMAGE_REFUSAL_CODES)[0]
    assert ImageRefused(code).code == code
    with pytest.raises(ValueError):
        ImageRefused("not_a_refusal")
