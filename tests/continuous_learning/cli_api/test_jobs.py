from continuous_learning.cli_api import jobs
from continuous_learning.cli_api.jobs import job_failed, job_text, progress_line, wait_for_job


def job(id, state, result=None, done=0, total=0, error=None, kind="ml_embed", phase=None):
    return {
        "id": id,
        "kind": kind,
        "state": state,
        "progress": {"done": done, "total": total, "unit": "images", "phase": phase},
        "result": result,
        "error_code": error,
    }


class Script:
    def __init__(self, answers):
        self.answers = list(answers)

    def call(self, method, path, body=None):
        return self.answers.pop(0)


def test_progress_line_shows_state_phase_and_counts():
    assert progress_line(job("j1", "running", done=2, total=5, phase="embedding")) == (
        "ml_embed running embedding 2/5 images"
    )
    assert progress_line(job("j1", "queued")) == "ml_embed queued"


def test_a_job_is_followed_until_it_ends_and_its_chain_too(monkeypatch, capsys):
    monkeypatch.setattr(jobs, "POLL_SECONDS", 0)
    api = Script(
        [
            job("j1", "running", done=1, total=2),
            job("j1", "done", {"next_job": "j2"}, done=2, total=2),
            job("j2", "done", kind="learn_and_suggest"),
        ]
    )
    last = wait_for_job(api, {"id": "j1"})
    assert last["id"] == "j2"
    err = capsys.readouterr().err.splitlines()
    assert err == ["ml_embed running 1/2 images", "ml_embed done 2/2 images", "learn_and_suggest done"]


def test_a_failed_job_stops_the_chain_and_counts_as_failed(monkeypatch):
    monkeypatch.setattr(jobs, "POLL_SECONDS", 0)
    api = Script([job("j1", "failed", {"next_job": "j2"}, error="device_unavailable")])
    last = wait_for_job(api, {"id": "j1"})
    assert job_failed(last)
    assert job_text(last) == "j1 ml_embed failed (device_unavailable)"
    assert not job_failed({"state": "done"})
    assert not job_failed(None)
