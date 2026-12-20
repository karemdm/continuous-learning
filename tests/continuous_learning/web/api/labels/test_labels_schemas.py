import pytest
from pydantic import ValidationError

from continuous_learning.web.api.labels import labels_schemas
from continuous_learning.web.api.labels.labels_schemas import BOXES_MAX, BoxesSet, BulkSet, ShapesSet


def test_the_boxes_of_an_image_need_a_revision_and_are_limited():
    assert BoxesSet(rev=0, boxes=[]).complete is False
    with pytest.raises(ValidationError):
        BoxesSet(rev=-1, boxes=[])
    with pytest.raises(ValidationError):
        BoxesSet(rev=0, boxes=[], absent=["c001"] * (BOXES_MAX + 1))


def test_a_batch_needs_its_images_and_a_class():
    with pytest.raises(ValidationError):
        BulkSet(image_ids=["a" * 16])


def test_the_pngs_of_a_shapes_request_are_limited_together_before_decoding(monkeypatch):
    monkeypatch.setattr(labels_schemas, "PNG_TOTAL_TEXT_MAX", 10)
    mask = {"class_id": "c001", "kind": "mask", "png": "A" * 6}
    assert len(ShapesSet(rev=0, shapes=[mask]).shapes) == 1
    with pytest.raises(ValidationError, match="together"):
        ShapesSet(rev=0, shapes=[mask, mask])
