import threading
import time

import pytest

from continuous_learning.archive import ahead
from continuous_learning.archive.ahead import in_order


def test_results_come_in_the_order_of_the_items_whatever_each_one_takes(monkeypatch):
    monkeypatch.setattr(ahead, "worker_count", lambda: 4)

    def slow_first(number):
        time.sleep(0.05 if number == 0 else 0)
        return number * 2

    assert list(in_order(slow_first, range(20))) == [number * 2 for number in range(20)]


def test_the_work_runs_on_several_threads_but_never_far_ahead_of_the_taker(monkeypatch):
    monkeypatch.setattr(ahead, "worker_count", lambda: 2)
    monkeypatch.setattr(ahead, "AHEAD_PER_WORKER", 1)
    started, names = [], set()

    def work(number):
        started.append(number)
        names.add(threading.current_thread().name)
        return number

    results = in_order(work, range(50))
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

    results = in_order(work, range(5))
    assert [next(results), next(results)] == [0, 1]
    with pytest.raises(OSError, match="disk"):
        next(results)
