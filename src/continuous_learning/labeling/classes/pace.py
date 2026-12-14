"""The pace of labeling, an estimate worked out only from the times stored in the labels (#1327).

Nothing is recorded about the person: the time is the ``updated.at`` every label already carries. The pace is
the labels of the last ``WINDOW_DAYS`` days divided by that many days, and it is given only when the type has
at least ``MIN_LABELS`` labels, because fewer say nothing about a pace.
"""

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

WINDOW_DAYS = 7
MIN_LABELS = 20


@dataclass(frozen=True)
class Pace:
    """The pace of labeling.

    Attributes:
        enough: True when there are at least ``MIN_LABELS`` labels (else no number is given).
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


def pace_of(times: list[str], labeled: int, now: datetime) -> Pace:
    """Work out the pace from the stored label times.

    Args:
        times: the times (ISO 8601) of the labels a person made (a time that cannot be read is skipped).
        labeled: the labeled images of the type.
        now: the current time (timezone aware).

    Returns:
        The pace; ``per_day`` is None below ``MIN_LABELS`` labels.
    """
    start = window_start(now)
    recent = 0
    for text in times:
        try:
            moment = datetime.fromisoformat(text)
        except ValueError:
            continue
        moment = moment if moment.tzinfo else moment.replace(tzinfo=UTC)
        if start <= moment <= now:
            recent += 1
    enough = labeled >= MIN_LABELS
    return Pace(enough, WINDOW_DAYS, recent, recent / WINDOW_DAYS if enough else None)
