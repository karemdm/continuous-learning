from continuous_learning.core import job as job_module
from continuous_learning.core.job import Job


def test_a_job_written_to_queue_json_reads_back_the_same_without_its_eta():
    job = Job(
        "j0003",
        "ml_train",
        "cpu",
        "p0001",
        "failed",
        "2026-01-01T00:00:00+00:00",
        params={"family": "x"},
        done=3,
        total=9,
        phase="train",
        error_code="disk_full",
        eta_seconds=40,
        device="cpu",
        resumed=1,
    )
    again = Job.from_json(job.to_json())
    assert again == Job(**{**job.__dict__, "eta_seconds": None})


def test_the_states_split_into_active_and_finished():
    assert job_module.ACTIVE_STATES == ("queued", "running")
    assert job_module.FINISHED_STATES == ("done", "failed", "cancelled")
