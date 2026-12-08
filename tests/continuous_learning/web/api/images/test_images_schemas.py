import pytest
from pydantic import ValidationError

from continuous_learning.web.api.images.images_schemas import PAGE_DEFAULT, PAGE_MAX, ImageIds


def test_the_default_page_fits_in_the_largest():
    assert 0 < PAGE_DEFAULT <= PAGE_MAX


def test_removing_images_needs_a_list_of_ids():
    with pytest.raises(ValidationError):
        ImageIds()
