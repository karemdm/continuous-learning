import itertools

from continuous_learning.data.archive.remap import JobRemap, job_ids, run_file_job


def test_job_ids_are_found_under_job_and_run_only():
    data = {
        "job": "j0003",
        "run": {"job": "j0010", "seq": 2},
        "suggestions": [{"run": "j0007"}, {"run": "r2"}],
        "name": "j0099",
        "card": {"job": "m4"},
    }
    assert job_ids(data) == {"j0003", "j0010", "j0007"}
    assert job_ids("j0001") == set()


def test_run_logs_are_named_after_their_job():
    assert run_file_job("models/runs/j0012.json") == "j0012"
    assert run_file_job("models/runs/m3.json") is None
    assert run_file_job("models/m1/card.json") is None


def test_new_ids_keep_the_order_of_the_old_ones_and_change_every_reference():
    counter = itertools.count(41)
    remap = JobRemap(["j0010", "j0002", "j0010"], lambda: next(counter))
    assert remap.mapping == {"j0002": "j0041", "j0010": "j0042"}
    data = {"job": "j0010", "run": {"job": "j0002"}, "name": "j0010", "list": [{"run": "j0002"}], "n": 1}
    assert remap.value(data) == {
        "job": "j0042",
        "run": {"job": "j0041"},
        "name": "j0010",
        "list": [{"run": "j0041"}],
        "n": 1,
    }
    assert remap.relative("models/runs/j0010.json") == "models/runs/j0042.json"
    assert remap.relative("models/runs/j0999.json") == "models/runs/j0999.json"
    assert remap.relative("labels/a.json") == "labels/a.json"
