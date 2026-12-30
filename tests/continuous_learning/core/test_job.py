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
        unit="epochs",
        phase="train",
        kept=2,
        error_code="disk_full",
        eta_seconds=40,
        device="cpu",
        resumed=1,
        crashes=1,
        earlier_seconds=15,
        cancel_requested=True,
    )
    again = Job.from_json(job.to_json())
    assert again == Job(**{**job.__dict__, "eta_seconds": None})
