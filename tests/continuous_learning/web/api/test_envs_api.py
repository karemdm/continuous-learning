import threading
import time
from dataclasses import replace
from pathlib import Path

import pytest

from continuous_learning.ml import envs
from continuous_learning.ml.devices import Device, Probe
from continuous_learning.ml.envs import EnvState, env_dir, venv_python, write_state

WAIT = 30
CPU = Device("cpu", "cpu", "x", None, 4)


class Devices:
    """A device probe whose ML Python has ``sam2`` or not, and that records the Python it is told to use."""

    def __init__(self, python, modules, ok=True):
        self.python = python
        self.modules = modules
        self.ok = ok

    def get(self, refresh=False):
        return Probe(
            python=str(self.python), ok=self.ok, python_version="3.12.4", devices=(CPU,), modules=self.modules
        )

    def use(self, python):
        self.python = python


class MakeVenv:
    """A stand-in for ``make_venv`` that lays out a venv with pip."""

    def __call__(self, server, folder):
        fake_venv(folder)


def fake_venv(folder):
    python = venv_python(folder)
    python.parent.mkdir(parents=True, exist_ok=True)
    python.write_bytes(b"")
    (folder / "pyvenv.cfg").write_text("home = x\n", encoding="utf-8")
    for site in (folder / "Lib" / "site-packages", folder / "lib" / "python3.12" / "site-packages"):
        (site / "pip").mkdir(parents=True)
        (site / "pip" / "__init__.py").write_text("", encoding="utf-8")
    return python


def poll(client, job_id):
    deadline = time.monotonic() + WAIT
    while time.monotonic() < deadline:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["state"] in ("done", "failed", "cancelled"):
            return job
        time.sleep(0.02)
    raise AssertionError(f"job {job_id} never ended")


def modules(client, sam):
    found = {name: "1.0" for name in client.app.state.devices.modules}
    return {**found, "sam2": "1.0" if sam else None}


def test_the_server_python_is_described_without_paths(client):
    devices = client.app.state.devices
    client.app.state.devices = Devices(Path("system") / "python", modules(client, sam=False))
    try:
        body = client.get("/api/envs").json()
    finally:
        client.app.state.devices = devices
    assert body["ml"]["kind"] == "server" and body["ml"]["python"] == "3.12.4"
    assert body["ml"]["can_install"] is False
    ml = next(item for item in body["ml"]["extras"] if item["id"] == "ml")
    assert "cls-finetune-timm" in ml["families"]
    assert all(item["id"] != "sam" for item in body["ml"]["extras"])
    assert "system" not in str(body) and "\\" not in str(body)


def test_a_probe_that_failed_lists_no_extras(client):
    client.app.state.devices = Devices(Path("p"), {}, ok=False)
    assert client.get("/api/envs").json()["ml"]["extras"] == []


def test_the_managed_environment_lists_the_extras_of_its_state(client):
    root = client.app.state.workspace.root
    python = fake_venv(env_dir(root))
    write_state(env_dir(root), EnvState(("sam",), "cpu"))
    client.app.state.devices = Devices(python, modules(client, sam=False))
    body = client.get("/api/envs").json()["ml"]
    assert (body["kind"], body["can_install"]) == ("managed", True)
    assert body["extras"] == [{"id": "sam", "families": ["det-matching-ntt"]}]
    assert str(root) not in str(body)


def test_an_external_environment_is_named_as_such(client):
    settings = client.app.state.settings
    client.app.state.settings = replace(settings, ml_python=Path("elsewhere"))
    try:
        body = client.get("/api/envs").json()["ml"]
        response = client.post("/api/envs/ml/create", json={"consent": True})
    finally:
        client.app.state.settings = settings
    assert body["kind"] == "external"
    assert (response.status_code, response.json()["code"]) == (409, "ml_env_external")


def test_the_create_needs_consent(client):
    response = client.post("/api/envs/ml/create", json={})
    assert (response.status_code, response.json()["code"]) == (409, "install_consent_required")
    assert client.get("/api/jobs").json()["jobs"] == []


def test_the_create_job_makes_the_environment_and_the_install_goes_into_it(client, monkeypatch):
    monkeypatch.setattr(envs, "make_venv", MakeVenv())
    root = client.app.state.workspace.root
    devices = Devices(Path("system") / "python", modules(client, sam=False))
    client.app.state.devices = devices
    response = client.post("/api/envs/ml/create", json={"consent": True})
    assert response.status_code == 202
    job = poll(client, response.json()["id"])
    assert (job["kind"], job["state"], job["device"]) == ("ml_env_create", "done", "cpu"), job
    assert "path" not in str(job["params"]) and str(root) not in str(job)
    assert devices.python == venv_python(env_dir(root))
    body = client.get("/api/envs").json()["ml"]
    assert (body["kind"], body["can_install"], body["extras"]) == ("managed", True, [])


def test_the_create_is_busy_while_an_ml_job_runs(client, monkeypatch):
    monkeypatch.setattr(envs, "make_venv", MakeVenv())
    scheduler = client.app.state.scheduler
    release = threading.Event()
    busy = scheduler.submit("ml_train", lambda context: release.wait(WAIT) and {}, None, {}, lane="cpu")
    try:
        response = client.post("/api/envs/ml/create", json={"consent": True})
        assert (response.status_code, response.json()["code"]) == (409, "ml_env_busy")
    finally:
        release.set()
    scheduler.wait(busy.id, WAIT)


@pytest.mark.parametrize("origin", ["http://evil.example", "null"])
def test_the_create_refuses_a_foreign_origin(client, origin):
    response = client.post("/api/envs/ml/create", json={"consent": True}, headers={"Origin": origin})
    assert response.status_code == 403
