import pytest

from continuous_learning.core.errors_labels import InvalidRequest
from continuous_learning.web.api.images.images_schemas import IDS_MAX
from continuous_learning.web.api.images.images_views import difference_of, listing_scope, parse_ids


def test_the_ids_filter_drops_blanks_and_repeats_and_keeps_the_order():
    assert parse_ids(None) is None
    assert parse_ids(" b, a ,,b,c ") == ["b", "a", "c"]


def test_the_ids_filter_refuses_too_many_ids():
    with pytest.raises(InvalidRequest):
        parse_ids(",".join(str(number) for number in range(IDS_MAX + 1)))


def test_a_job_needs_its_task():
    with pytest.raises(InvalidRequest):
        listing_scope(None, None, "p0001", "classification", None, 1, None)


def test_how_different_an_anomaly_answer_is_reads_the_score_of_its_side():
    assert difference_of({"class": "c002", "score": 0.7}, "c001") == 0.7
    assert difference_of({"class": "c001", "score": 0.7}, "c001") == pytest.approx(0.3)
    assert difference_of({"class": "c001"}, "c001") == -1.0  # an answer without a score goes last
