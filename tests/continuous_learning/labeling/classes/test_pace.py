from datetime import UTC, datetime, timedelta

import pytest

from continuous_learning.labeling.classes.pace import MIN_LABELS, WINDOW_DAYS, pace_of, window_start

NOW = datetime(2026, 12, 14, 12, 0, tzinfo=UTC)


def at(days_ago):
    return (NOW - timedelta(days=days_ago)).isoformat()


def test_the_window_is_seven_days():
    assert window_start(NOW) == NOW - timedelta(days=WINDOW_DAYS) and WINDOW_DAYS == 7


def test_the_pace_is_the_labels_of_the_window_per_day():
    times = [at(0.5), at(1), at(3), at(6.9)] + [at(20)] * 30
    pace = pace_of(times, 40, NOW)
    assert pace.enough and pace.recent == 4 and pace.per_day == pytest.approx(4 / 7)


@pytest.mark.parametrize("labeled", [0, MIN_LABELS - 1])
def test_below_twenty_labels_there_is_no_number(labeled):
    pace = pace_of([at(1)] * 5, labeled, NOW)
    assert not pace.enough and pace.per_day is None and pace.recent == 5


def test_exactly_twenty_labels_is_enough():
    assert pace_of([], 20, NOW).per_day == 0


def test_a_time_that_cannot_be_read_or_lies_in_the_future_is_skipped():
    pace = pace_of(["yesterday", at(-1), at(1), "2026-12-13T10:00:00"], 25, NOW)
    assert pace.recent == 2  # a time without a zone is taken as UTC
