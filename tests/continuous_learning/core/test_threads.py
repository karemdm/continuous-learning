"""Tests of core.threads: a worker on the processor leaves one thread free unless the pace is the fastest."""

from continuous_learning.core import threads


def test_balanced_leaves_one_thread_and_fastest_takes_them_all():
    try:
        assert threads.cpu_threads(8) == 7 and threads.cpu_threads(1) == 1 and threads.cpu_threads(0) == 1
        threads.set_pace(threads.FASTEST)
        assert threads.cpu_threads(8) == 8 and threads.pace() == "fastest"
        threads.set_pace("unknown")
        assert threads.pace() == threads.BALANCED and threads.cpu_threads() >= 1
    finally:
        threads.set_pace(threads.BALANCED)
