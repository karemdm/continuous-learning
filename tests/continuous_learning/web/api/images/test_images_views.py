import pytest

from continuous_learning.core.errors_labels import InvalidRequest
from continuous_learning.web.api.images.images_schemas import IDS_MAX
from continuous_learning.web.api.images.images_views import listing_scope, parse_ids


def test_the_ids_filter_drops_blanks_and_repeats_and_keeps_the_order():
    assert parse_ids(None) is None
    assert parse_ids(" b, a ,,b,c ") == ["b", "a", "c"]


def test_the_ids_filter_refuses_too_many_ids():
    with pytest.raises(InvalidRequest):
        parse_ids(",".join(str(number) for number in range(IDS_MAX + 1)))


def test_a_job_needs_its_task():
    with pytest.raises(InvalidRequest):
        listing_scope(None, None, "p0001", "classification", None, 1, None)
