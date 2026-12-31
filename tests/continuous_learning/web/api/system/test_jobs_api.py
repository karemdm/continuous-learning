import dataclasses
import threading
import time
from functools import partial

import pytest
from fastapi.testclient import TestClient
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

from continuous_learning.core.errors import AppError
from continuous_learning.core.errors_projects import DiskFull
from continuous_learning.core.job import Job
from continuous_learning.core.restart import Resume
from continuous_learning.ml.core.protocol import STOP_FILE
from continuous_learning.ml.core.run_folder import run_dir
from continuous_learning.web.api.job_schemas import JobOut, ProgressOut, job_out
from continuous_learning.web.api.system.jobs_api import as_actions
from continuous_learning.web.app import create_app

WAIT = 30
BASE_URL = "http://127.0.0.1:8096"


def hold(started, gate, context):
    started.set()
    context.progress(2, 10)
    assert gate.wait(WAIT)
    return {"ok": True}


def fail(context):
    raise DiskFull("somewhere")


def spin(started, context):
    started.set()
    while not context.cancelled():
        threading.Event().wait(0.001)
    return {"stopped": True}


def poll(client, job_id, state):
    """Poll like the interface does, but bounded."""
    deadline = time.monotonic() + WAIT
    while time.monotonic() < deadline:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["state"] == state:
            return job
        time.sleep(0.005)
    raise AssertionError(f"job {job_id} never reached {state}")


@pytest.fixture
def scheduler(client):
    return client.app.state.scheduler


def test_the_list_is_empty_at_first(client):
    response = client.get("/api/jobs")
    assert response.status_code == 200 and response.json() == {"jobs": [], "total": 0}


def test_a_job_has_the_shape_the_interface_polls(client, scheduler, monkeypatch):
    now = [100.0]  # a fixed clock: the ETA does not depend on how fast the machine runs the test
    monkeypatch.setattr(scheduler, "_clock", lambda: now[0])
    started, gate = threading.Event(), threading.Event()
    job = scheduler.submit("demo", partial(hold, started, gate), "p0001", {"path": "x"})
    assert started.wait(WAIT)
    body = client.get(f"/api/jobs/{job.id}").json()
    assert body == {
        "id": job.id,
        "kind": "demo",
        "lane": "light",
        "project": "p0001",
        "state": "running",
        "progress": {"done": 2, "total": 10, "unit": "items", "phase": None, "kept": 0},
        "eta_seconds": None,
        "created": body["created"],
        "started": body["started"],
        "finished": None,
        "params": {"path": "x"},
        "result": None,
        "error_code": None,
        "error_params": {},
        "device": None,
        "resumed": 0,
        "cancel_requested": False,
        "earlier_seconds": 0,
        "resumable": False,
        "pausable": False,
        "ahead": 0,
    }
    assert body["created"] and body["started"]
    now[0] += 6  # past 5 s at 2 of 10: 6 s for 2 gives 24 s for the 8 left
    assert client.get(f"/api/jobs/{job.id}").json()["eta_seconds"] == 24
    gate.set()
    done = poll(client, job.id, "done")
    assert done["result"] == {"ok": True} and done["finished"]


def test_the_progress_of_a_job_names_its_phase(client, scheduler):
    started, gate = threading.Event(), threading.Event()

    def phased(context):
        started.set()
        context.progress(3, 4, "bytes", "download", kept=1)
        assert gate.wait(WAIT)
        return {}

    job = scheduler.submit("demo", phased)
    assert started.wait(WAIT)
    assert client.get(f"/api/jobs/{job.id}").json()["progress"] == {
        "done": 3,
        "total": 4,
        "unit": "bytes",
        "phase": "download",
        "kept": 1,
    }
    assert client.get("/api/jobs").json()["jobs"][0]["progress"]["phase"] == "download"
    gate.set()


def test_list_is_newest_first_and_filters_by_project(client, scheduler):
    first = scheduler.submit("demo", lambda context: {}, "p0001")
    second = scheduler.submit("demo", lambda context: {}, "p0002")
    scheduler.wait(second.id, WAIT)
    ids = [item["id"] for item in client.get("/api/jobs").json()["jobs"]]
    assert ids == [second.id, first.id]
    only = client.get("/api/jobs", params={"project": "p0001"}).json()["jobs"]
    assert [item["id"] for item in only] == [first.id]
    assert client.get("/api/jobs", params={"project": "p0009"}).json() == {"jobs": [], "total": 0}


def imported(context):
    names = [{"name": "a.png"}, {"name": "b.png"}]
    return {"counts": {"duplicates": 2}, "duplicates": names, "refused": {"box": 1}}


def test_the_list_leaves_out_the_files_an_import_names_and_the_job_itself_keeps_them(client, scheduler):
    job = scheduler.submit("demo", imported)
    scheduler.wait(job.id, WAIT)
    listed = client.get("/api/jobs").json()["jobs"][0]["result"]
    assert listed == {"counts": {"duplicates": 2}, "refused": {"box": 1}}
    assert len(client.get(f"/api/jobs/{job.id}").json()["result"]["duplicates"]) == 2


def test_unknown_job_is_404_in_both_languages(client):
    response = client.get("/api/jobs/j9999")
    assert (response.status_code, response.json()["code"]) == (404, "job_not_found")
    assert response.json()["params"] == {"job": "j9999"} and "j9999" not in response.json()["detail"]
    assert client.post("/api/jobs/j9999/cancel").status_code == 404
    pt = client.get("/api/jobs/j9999", headers={"Accept-Language": "pt-BR"}).json()["detail"]
    assert "não existe" in pt


def test_a_failed_job_carries_the_code_and_params_never_a_traceback(client, scheduler):
    job = scheduler.submit("demo", fail)
    body = poll(client, job.id, "failed")
    assert (body["error_code"], body["error_params"]) == ("disk_full", {})
    assert "somewhere" not in client.get(f"/api/jobs/{job.id}").text
    assert "Traceback" not in client.get(f"/api/jobs/{job.id}").text


def test_a_failed_job_with_a_decimal_in_its_error_params_is_listed(client, scheduler):
    params = {"model": 17, "difference": 0.4224069118499756, "name": {"pt": "a", "en": "b"}}
    job = Job(
        "j0001",
        "ml_export",
        "cpu",
        None,
        "failed",
        "2026-01-01T00:00:00+00:00",
        error_code="x",
        error_params=params,
    )
    assert job_out(job).error_params == params
    broken = scheduler.submit(
        "demo", lambda context: (_ for _ in ()).throw(AppError("export_check_failed", params))
    )
    poll(client, broken.id, "failed")
    assert client.get("/api/jobs").status_code == 200
    body = client.get(f"/api/jobs/{broken.id}")
    assert body.status_code == 200
    assert body.json()["error_params"]["difference"] == 0.4224069118499756
    assert body.json()["error_params"]["model"] == 17


def test_cancel_a_queued_job(client, scheduler):
    started, gate = threading.Event(), threading.Event()
    scheduler.submit("demo", partial(hold, started, gate))
    assert started.wait(WAIT)
    waiting = scheduler.submit("demo", fail)
    response = client.post(f"/api/jobs/{waiting.id}/cancel")
    assert response.status_code == 200 and response.json()["state"] == "cancelled"
    gate.set()


def test_cancel_a_running_job_then_it_stops(client, scheduler):
    started = threading.Event()
    job = scheduler.submit("demo", partial(spin, started))
    assert started.wait(WAIT)
    response = client.post(f"/api/jobs/{job.id}/cancel")
    assert response.status_code == 200 and response.json()["state"] in ("running", "cancelled")
    assert response.json()["cancel_requested"] is True
    assert poll(client, job.id, "cancelled")["result"] == {"stopped": True}


def test_cancel_a_finished_job_is_409(client, scheduler):
    job = scheduler.submit("demo", lambda context: {})
    scheduler.wait(job.id, WAIT)
    response = client.post(f"/api/jobs/{job.id}/cancel")
    assert (response.status_code, response.json()["code"]) == (409, "job_finished")
    assert response.json()["params"] == {"job": job.id, "state": "done"}


def test_resume_puts_a_cancelled_job_back_with_its_id_and_refuses_one_that_cannot(client, scheduler):
    scheduler.remakes.add("demo", lambda: scheduler.submit("demo", lambda context: {"again": True}))
    with scheduler.hold():
        kept = scheduler.cancel(scheduler.submit("demo", fail, resume=Resume("demo", {})).id)
        plain = scheduler.cancel(scheduler.submit("demo", fail).id)
    assert client.get(f"/api/jobs/{kept.id}").json()["resumable"] is True
    assert client.get(f"/api/jobs/{plain.id}").json()["pausable"] is False
    response = client.post(f"/api/jobs/{kept.id}/resume")
    assert response.status_code == 200 and response.json()["state"] == "queued"
    assert poll(client, kept.id, "done")["resumed"] == 1
    refused = client.post(f"/api/jobs/{plain.id}/resume")
    assert (refused.status_code, refused.json()["code"]) == (409, "job_not_resumable")


def test_keep_best_asks_a_running_fine_tuning_of_classes_to_stop_and_keep_its_best_epoch(client, scheduler):
    started = threading.Event()
    job = scheduler.submit("ml_train", partial(spin, started), "p0001", {"type": "classification"})
    assert started.wait(WAIT)
    response = client.post(f"/api/jobs/{job.id}/keep-best")
    assert response.status_code == 200 and response.json()["cancel_requested"] is False
    assert (run_dir(scheduler.workspace.root, job.id) / STOP_FILE).is_file()
    client.post(f"/api/jobs/{job.id}/cancel")
    poll(client, job.id, "cancelled")


def test_keep_best_is_refused_for_other_jobs_and_for_a_job_that_ended(client, scheduler):
    started = threading.Event()
    boxes = scheduler.submit("ml_train", partial(spin, started), "p0001", {"type": "detection"})
    assert started.wait(WAIT)
    refused = client.post(f"/api/jobs/{boxes.id}/keep-best")
    assert (refused.status_code, refused.json()["code"]) == (422, "invalid_request")
    assert not (run_dir(scheduler.workspace.root, boxes.id) / STOP_FILE).exists()
    client.post(f"/api/jobs/{boxes.id}/cancel")
    ended = poll(client, boxes.id, "cancelled")
    assert client.post(f"/api/jobs/{ended['id']}/keep-best").json()["code"] == "job_finished"
    assert client.post("/api/jobs/j9999/keep-best").status_code == 404


def test_the_history_survives_a_restart(settings):
    app = create_app(settings)
    started, gate = threading.Event(), threading.Event()
    with TestClient(app, base_url=BASE_URL) as client:
        done = app.state.scheduler.submit("demo", lambda context: {"n": 1}, "p0001")
        app.state.scheduler.wait(done.id, WAIT)
        app.state.scheduler.submit("demo", partial(hold, started, gate))
        assert started.wait(WAIT)
        gate.set()  # lets the worker end cleanly when the app closes
    again = create_app(dataclasses.replace(settings))
    with TestClient(again, base_url=BASE_URL) as client:
        jobs = {item["id"]: item for item in client.get("/api/jobs").json()["jobs"]}
        assert jobs[done.id]["state"] == "done" and jobs[done.id]["result"] == {"n": 1}
        assert len(jobs) == 2
        later = again.state.scheduler.submit("demo", lambda context: {})
        assert later.id == "j0003"


def test_closing_the_app_interrupts_the_running_job_and_a_queued_one_at_the_next_start(settings):
    app = create_app(settings)
    started = threading.Event()
    with TestClient(app, base_url=BASE_URL):
        running = app.state.scheduler.submit("demo", partial(spin, started))
        assert started.wait(WAIT)
        waiting = app.state.scheduler.submit("demo", lambda context: {})
    stopped = app.state.scheduler.get(running.id)
    assert (stopped.state, stopped.error_code) == ("failed", "interrupted")
    again = create_app(dataclasses.replace(settings))
    with TestClient(again, base_url=BASE_URL) as client:
        body = client.get(f"/api/jobs/{waiting.id}").json()
        assert (body["state"], body["error_code"]) == ("failed", "interrupted")


def test_a_job_that_went_back_to_the_queue_says_how_many_times():
    job = Job("j0001", "ml_train", "cpu", "p0001", "running", "2026-01-01T00:00:00+00:00", resumed=1)
    assert job_out(job).resumed == 1
    assert job_out(dataclasses.replace(job, earlier_seconds=15)).earlier_seconds == 15


def test_openapi_lists_the_job_routes(client):
    paths = client.get("/api/openapi.json").json()["paths"]
    assert {
        "/api/jobs",
        "/api/jobs/{job_id}",
        "/api/jobs/{job_id}/cancel",
        "/api/jobs/{job_id}/resume",
        "/api/jobs/{job_id}/keep-best",
    } <= set(paths)


def ended(job_id, minute, kind="demo", **extra):
    """A job that ran 30 s from 10:<minute>."""
    times = {"started": f"2026-12-18T10:{minute}:00+00:00", "finished": f"2026-12-18T10:{minute}:30+00:00"}
    return Job(id=job_id, kind=kind, lane="cpu", project="p1", state="done", created="", **times, **extra)


def test_as_actions_lists_the_running_first_then_by_end_and_folds_a_finished_step_into_its_action():
    learn = ended("j4", "20", kind="ml_train", earlier_seconds=5)
    embed = ended("j3", "10", kind="ml_embed", params={"step_of": "learn"}, result={"next_job": "j4"})
    lone = ended("j2", "30", kind="ml_embed", params={"step_of": "learn"}, result={"next_job": "j9"})
    running = Job(id="j1", kind="demo", lane="cpu", project="p1", state="running", created="")
    shown = as_actions([running, learn, embed, lone, ended("j0", "40")])
    assert [job.id for job in shown] == ["j1", "j0", "j2", "j4"]  # newest end first; the embedding left out
    assert shown[3].earlier_seconds == 5 + 30  # the learning row gives the whole time, the embedding included


def test_the_list_of_actions_is_asked_with_actions(client, scheduler):
    first = scheduler.submit("demo", lambda context: {}, "p0001")
    scheduler.wait(first.id, WAIT)
    listed = client.get("/api/jobs", params={"actions": "true"}).json()
    assert [item["id"] for item in listed["jobs"]] == [first.id] and listed["total"] == 1


def test_the_jobs_the_app_starts_by_itself_are_left_out_unless_they_fail(client, scheduler):
    shown = scheduler.submit("demo", lambda context: {}, "p0001")
    checked = scheduler.submit("curation_health", lambda context: {}, "p0001", {"by_app": 1})
    prepared = scheduler.submit("ml_sam_encode", lambda context: {}, "p0001", {"download": False})
    downloading = scheduler.submit("ml_sam_encode", lambda context: {}, "p0001", {"download": True})
    broken = scheduler.submit("curation_health", fail, "p0001", {"by_app": 1})
    for job in (shown, checked, prepared, downloading, broken):
        scheduler.wait(job.id, WAIT)
    everything = client.get("/api/jobs").json()
    assert everything["total"] == 5
    listed = client.get("/api/jobs", params={"hide_internal": "true"}).json()
    assert {item["id"] for item in listed["jobs"]} == {shown.id, downloading.id, broken.id}
    assert listed["total"] == 3


def test_the_list_filters_by_state_and_kind_and_pages(client, scheduler):
    made = [scheduler.submit(kind, lambda context: {}, "p0001") for kind in ("a", "b", "a", "a")]
    broken = scheduler.submit("b", fail, "p0001")
    for job in [*made, broken]:
        scheduler.wait(job.id, WAIT)
    kinds = client.get("/api/jobs", params={"kind": "a"}).json()
    assert [item["id"] for item in kinds["jobs"]] == [made[3].id, made[2].id, made[0].id]
    page = client.get("/api/jobs", params={"kind": "a", "limit": 1, "offset": 1}).json()
    assert ([item["id"] for item in page["jobs"]], page["total"]) == ([made[2].id], 3)
    failed = client.get("/api/jobs", params=[("state", "failed"), ("state", "cancelled")]).json()
    assert [item["id"] for item in failed["jobs"]] == [broken.id]
    wrong = client.get("/api/jobs", params={"state": "lost"}).json()
    assert wrong["code"] == "invalid_request" and wrong["params"]["fields"].startswith("state")
    assert client.get("/api/jobs", params={"limit": 0}).status_code == 422


def test_a_finished_job_can_be_removed_from_the_history(client, scheduler):
    job = scheduler.submit("demo", lambda context: {})
    scheduler.wait(job.id, WAIT)
    response = client.delete(f"/api/jobs/{job.id}")
    assert response.status_code == 200 and response.json()["id"] == job.id
    assert client.get(f"/api/jobs/{job.id}").status_code == 404
    assert client.delete(f"/api/jobs/{job.id}").status_code == 404


def test_a_waiting_or_running_job_stays_in_the_history(client, scheduler):
    started, gate = threading.Event(), threading.Event()
    running = scheduler.submit("demo", partial(hold, started, gate))
    assert started.wait(WAIT)
    response = client.delete(f"/api/jobs/{running.id}")
    assert (response.status_code, response.json()["code"]) == (409, "job_active")
    assert response.json()["params"] == {"job": running.id, "state": "running"}
    gate.set()


def test_clearing_takes_the_finished_jobs_only(client, scheduler):
    done = scheduler.submit("demo", lambda context: {}, "p0001")
    other = scheduler.submit("demo", fail, "p0002")
    scheduler.wait(done.id, WAIT)
    scheduler.wait(other.id, WAIT)
    started, gate = threading.Event(), threading.Event()
    running = scheduler.submit("demo", partial(hold, started, gate), "p0001")
    assert started.wait(WAIT)
    assert client.delete("/api/jobs", params={"project": "p0001"}).json() == {"removed": [done.id]}
    assert client.delete("/api/jobs").json() == {"removed": [other.id]}
    assert [item["id"] for item in client.get("/api/jobs").json()["jobs"]] == [running.id]
    gate.set()


def test_a_queued_job_says_how_many_jobs_it_waits_for(client, scheduler):
    started, gate = threading.Event(), threading.Event()
    running = scheduler.submit("demo", partial(hold, started, gate))
    assert started.wait(WAIT)
    waiting = scheduler.submit("demo", partial(hold, threading.Event(), gate))
    assert client.get(f"/api/jobs/{waiting.id}").json()["ahead"] == 1
    assert client.get(f"/api/jobs/{running.id}").json()["ahead"] == 0
    gate.set()
    assert poll(client, waiting.id, "done")["ahead"] == 0


@needs_node
def test_the_job_helper_of_the_js_tests_has_every_field_the_server_sends_and_no_other():
    made = dom_run(("components", "shapes", "sam-config.js"), "return jobOut();")
    assert set(made) == set(JobOut.model_fields)
    assert set(made["progress"]) == set(ProgressOut.model_fields)
