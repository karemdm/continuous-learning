"""The pace of labeling, an estimate worked out only from the times stored in the labels.

Nothing is recorded about the person: the time is the ``updated.at`` every label already carries. The pace is
the labels of the last ``WINDOW_DAYS`` days divided by that many days, and it is given only when the type has
at least ``MIN_LABELS`` labels, because fewer say nothing about a pace. A project younger than
``WINDOW_DAYS`` days counts over its own age, in whole days, and gives no number before
``MIN_HISTORY_DAYS`` days.
"""

import math
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

WINDOW_DAYS = 7
MIN_LABELS = 20
MIN_HISTORY_DAYS = 2


@dataclass(frozen=True)
class Pace:
    """The pace of labeling.

    Attributes:
        enough: True when there are at least ``MIN_LABELS`` labels and ``MIN_HISTORY_DAYS`` days of
            history (else no number is given).
        window_days: the days counted.
        recent: the images a person labeled in the window.
        per_day: ``recent`` divided by ``window_days``, or None when ``enough`` is False.
    """

    enough: bool
    window_days: int
    recent: int
    per_day: float | None


def window_start(now: datetime) -> datetime:
    """Give the start of the window.

    Args:
        now: the current time (timezone aware).

    Returns:
        ``now`` minus ``WINDOW_DAYS`` days.
    """
    return now - timedelta(days=WINDOW_DAYS)


def read_time(text: str) -> datetime | None:
    """Read a stored time.

    Args:
        text: a time (ISO 8601); one without a zone is taken as UTC.

    Returns:
        The time, timezone aware, or None when it cannot be read.
    """
    try:
        moment = datetime.fromisoformat(text)
    except ValueError:
        return None
    return moment if moment.tzinfo else moment.replace(tzinfo=UTC)


def window_days(now: datetime, since: datetime | None) -> int:
    """Give the days the pace is counted over.

    Args:
        now: the current time (timezone aware).
        since: when the project was created, or None when unknown.

    Returns:
        ``WINDOW_DAYS``, or the age of a younger project rounded up to whole days (0 under
        ``MIN_HISTORY_DAYS``).
    """
    if since is None:
        return WINDOW_DAYS
    age = (now - since) / timedelta(days=1)
    return 0 if age < MIN_HISTORY_DAYS else min(WINDOW_DAYS, math.ceil(age))


def pace_of(times: list[str], labeled: int, now: datetime, since: datetime | None = None) -> Pace:
    """Work out the pace from the stored label times.

    Args:
        times: the times (ISO 8601) of the labels a person made (a time that cannot be read is skipped).
        labeled: the labeled images of the type.
        now: the current time (timezone aware).
        since: when the project was created (a younger project counts over its age), or None.

    Returns:
        The pace; ``per_day`` is None below ``MIN_LABELS`` labels or ``MIN_HISTORY_DAYS`` days of history.
    """
    days = window_days(now, since)
    start = now - timedelta(days=days)
    moments = (read_time(text) for text in times)
    recent = sum(1 for moment in moments if moment is not None and start <= moment <= now)
    enough = labeled >= MIN_LABELS and days > 0
    return Pace(enough, days, recent, recent / days if enough else None)
