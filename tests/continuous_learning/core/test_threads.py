"""Tests of core.threads: the threads of a worker on the processor and of the file work of a job."""

import threading
import time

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


def test_the_file_work_uses_the_cores_but_one_within_bounds(monkeypatch):
    for cores, count in ((None, 1), (1, 1), (2, 1), (4, 3), (64, threads.MAX_WORKERS)):
        monkeypatch.setattr(threads.os, "cpu_count", lambda cores=cores: cores)
        assert threads.worker_count() == count


def test_results_come_in_the_order_of_the_items_whatever_each_one_takes(monkeypatch):
    monkeypatch.setattr(threads, "worker_count", lambda: 4)

    def slow_first(number):
        time.sleep(0.05 if number == 0 else 0)
        return number * 2

    assert list(threads.in_order(slow_first, range(20))) == [number * 2 for number in range(20)]


def test_the_work_runs_on_several_threads_but_never_far_ahead_of_the_taker(monkeypatch):
    monkeypatch.setattr(threads, "worker_count", lambda: 2)
    monkeypatch.setattr(threads, "AHEAD_PER_WORKER", 1)
    started, names = [], set()

    def work(number):
        started.append(number)
        names.add(threading.current_thread().name)
        return number

    results = threads.in_order(work, range(50))
    assert next(results) == 0
    time.sleep(0.1)
    assert len(started) <= 3  # the window of two, plus the one that refilled it
    results.close()
    assert not any(name == threading.main_thread().name for name in names)


def test_a_failure_is_raised_where_its_result_is_taken():
    def work(number):
        if number == 2:
            raise OSError("disk")
        return number

    results = threads.in_order(work, range(5))
    assert [next(results), next(results)] == [0, 1]
    with pytest.raises(OSError, match="disk"):
        next(results)
