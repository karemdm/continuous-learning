from continuous_learning.core.job import Job
from continuous_learning.web.api.job_schemas import job_out


def make_job(result):
    return Job("j1", "import", "light", "p0001", "done", "2026-01-01T00:00:00+00:00", {}, result=result)


def test_a_listed_job_leaves_out_the_file_lists_of_an_import_but_keeps_their_counts():
    job = make_job({"refused": ["a.jpg"], "duplicates": 2, "added": 5})
    assert job_out(job, listed=True).result == {"duplicates": 2, "added": 5}
    assert job_out(job).result == {"refused": ["a.jpg"], "duplicates": 2, "added": 5}


def test_the_answer_carries_the_progress_and_the_jobs_ahead():
    answer = job_out(make_job(None), ahead=3)
    assert answer.ahead == 3 and answer.result is None
    assert answer.progress.done == 0 and answer.progress.unit == "items"
