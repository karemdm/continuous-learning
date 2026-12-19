import pytest

from continuous_learning.core.errors_labels import InvalidRequest
from continuous_learning.core.errors_projects import TypeNotAvailable
from continuous_learning.web.api.labels.suggestion_schemas import ReviewOpIn, ReviewSet
from continuous_learning.web.api.labels.suggestion_views import SCOPE_TYPES, edited_size, scope_pool


def test_the_scope_is_the_types_of_boxes_shapes_and_classes_of_the_image():
    assert SCOPE_TYPES == {"detection", "segmentation", "classification", "anomaly"}


def test_a_pool_refuses_a_type_without_suggestions_to_review_and_a_job_without_a_task():
    with pytest.raises(TypeNotAvailable):
        scope_pool(None, None, "p0001", "nothing", None, None)
    with pytest.raises(InvalidRequest):
        scope_pool(None, None, "p0001", "detection", None, 1)


def test_no_edited_pixels_mean_no_size():
    body = ReviewSet(rev=1, ops=[ReviewOpIn(id="s1", action="accept")])
    assert edited_size(None, "p0001", "a" * 16, "segmentation", body) is None
