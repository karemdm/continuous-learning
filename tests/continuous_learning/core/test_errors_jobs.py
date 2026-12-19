"""Tests of core.errors_jobs."""

from continuous_learning.core.errors_jobs import JobFinished, TaskJobNotFound, TaskNameEmpty


def test_job_and_task_errors_carry_what_their_text_needs():
    assert JobFinished("j0001", "done").params == {"job": "j0001", "state": "done"}
    assert TaskJobNotFound(2, 5, 3).params == {"task": 2, "job": 5, "jobs": 3}
    assert TaskNameEmpty().params == {}
