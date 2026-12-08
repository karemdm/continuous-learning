import pytest
from pydantic import ValidationError

from continuous_learning.web.api.labels.labels_schemas import BOXES_MAX, BoxesSet, BulkSet


def test_the_boxes_of_an_image_need_a_revision_and_are_limited():
    assert BoxesSet(rev=0, boxes=[]).complete is False
    with pytest.raises(ValidationError):
        BoxesSet(rev=-1, boxes=[])
    with pytest.raises(ValidationError):
        BoxesSet(rev=0, boxes=[], absent=["c001"] * (BOXES_MAX + 1))


def test_a_batch_needs_its_images_and_a_class():
    with pytest.raises(ValidationError):
        BulkSet(image_ids=["a" * 16])
