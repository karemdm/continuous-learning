"""Tests of core.threads: a worker on the processor leaves one thread free unless the pace is the fastest."""

import pytest

from continuous_learning.core import threads


@pytest.fixture(autouse=True)
def balanced_after():
    """Every test leaves the pace balanced, as the process starts."""
    yield
    threads.set_pace(threads.BALANCED)


def test_balanced_leaves_one_thread_free():
    assert threads.cpu_threads(8) == 7


def test_one_or_no_thread_still_gives_one():
    assert threads.cpu_threads(1) == 1 and threads.cpu_threads(0) == 1


def test_fastest_takes_every_thread():
    threads.set_pace(threads.FASTEST)
    assert threads.cpu_threads(8) == 8 and threads.pace() == "fastest"


def test_an_unknown_pace_means_balanced():
    threads.set_pace(threads.FASTEST)
    threads.set_pace("unknown")
    assert threads.pace() == threads.BALANCED and threads.cpu_threads() >= 1
