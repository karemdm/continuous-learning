import threading
from dataclasses import replace
from pathlib import Path

import pytest
from tests.continuous_learning.web.conftest import wait_for_job

from continuous_learning.ml.catalog import uninstall
from continuous_learning.ml.catalog.install import PipRun
from continuous_learning.ml.envs import envs, files
from continuous_learning.ml.envs.devices import Device, Probe
from continuous_learning.ml.envs.envs import EnvState, env_dir, read_state, venv_python, write_state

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


def follow_ok(command, context, steps, timeout=0, phase=None):
    return PipRun(0, False, False, "C:/secret", 1)


def managed_env(client, extras=("ml", "onnx")):
    root = client.app.state.workspace.root
    python = fake_venv(env_dir(root))
    write_state(env_dir(root), EnvState(extras, "cpu"))
    client.app.state.devices = Devices(python, modules(client, sam=True))
    return root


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
    components = {item["id"]: item for item in body["ml"]["components"]}
    assert components["onnx"] == {
        "id": "onnx",
        "licences": ["Apache-2.0", "MIT"],
        "source": "https://github.com/onnx/onnx",
    }


def test_a_probe_that_failed_lists_no_extras(client):
    client.app.state.devices = Devices(Path("p"), {}, ok=False)
    assert client.get("/api/envs").json()["ml"]["extras"] == []


def test_the_managed_environment_lists_the_extras_of_its_state(client):
    root = client.app.state.workspace.root
    python = fake_venv(env_dir(root))
    write_state(env_dir(root), EnvState(("sam",), "cpu"))
    client.app.state.devices = Devices(python, {})
    body = client.get("/api/envs").json()["ml"]
    assert (body["kind"], body["can_install"]) == ("managed", True)
    assert body["extras"] == [
        {
            "id": "sam",
            "families": [
                "det-matching-ntt",
                "ins-derived-boxsam",
                "ins-matching-ntt",
                "int-sam21",
                "sem-matching-gfsam",
                "sem-matching-matcher",
                "sem-matching-sansa",
            ],
            "removable": True,
            "shared_with": [],
        }
    ]
    assert str(root) not in str(body)


def test_the_managed_environment_names_the_extras_a_canceled_rebuild_left_out(client):
    root = client.app.state.workspace.root
    python = fake_venv(env_dir(root))
    write_state(env_dir(root), EnvState((), "cpu", ("ml",)))
    client.app.state.devices = Devices(python, {})
    body = client.get("/api/envs").json()["ml"]
    assert (body["extras"], body["pending"]) == ([], ["ml"])


def test_the_managed_environment_also_lists_what_came_with_another_extra_and_keeps_it_from_removal(client):
    root = client.app.state.workspace.root
    python = fake_venv(env_dir(root))
    write_state(env_dir(root), EnvState(("ml", "mobilesam"), "cpu"))
    client.app.state.devices = Devices(python, modules(client, sam=True))
    extras = {item["id"]: item for item in client.get("/api/envs").json()["ml"]["extras"]}
    assert (extras["mobilesam"]["removable"], extras["mobilesam"]["shared_with"]) == (True, [])
    assert (extras["ml"]["removable"], extras["ml"]["shared_with"]) == (False, ["mobilesam"])
    maskrcnn = extras["maskrcnn"]
    assert (maskrcnn["removable"], maskrcnn["shared_with"]) == (False, ["ml", "mobilesam"])
    families = {item["id"]: item for item in client.get("/api/families").json()["families"]}
    assert families["cls-finetune-timm"]["can_remove"] is False
    assert families["int-mobilesam"]["can_remove"] is True
    response = client.post("/api/ml/uninstall", json={"extra": "ml", "consent": True})
    assert response.status_code == 422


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
    assert (response.status_code, response.json()["code"]) == (409, "ml_env_create_consent_required")
    assert client.get("/api/jobs").json()["jobs"] == []


def test_the_create_job_makes_the_environment_and_the_install_goes_into_it(client, monkeypatch):
    monkeypatch.setattr(envs, "make_venv", MakeVenv())
    root = client.app.state.workspace.root
    devices = Devices(Path("system") / "python", {})
    client.app.state.devices = devices
    response = client.post("/api/envs/ml/create", json={"consent": True})
    assert response.status_code == 202
    job = wait_for_job(client, response.json()["id"])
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


@pytest.mark.parametrize("extra", ["..", "C:/x", "/abs", "ml;rm", "m l", "ML", "", "zzz"])
def test_a_forged_extra_is_refused_and_nothing_runs(client, extra):
    managed_env(client)
    response = client.post("/api/ml/uninstall", json={"extra": extra, "consent": True, "force": True})
    assert response.status_code == 422
    assert client.get("/api/jobs").json()["jobs"] == []


def test_the_removal_without_consent_says_what_stops_working(client):
    managed_env(client)
    response = client.post("/api/ml/uninstall", json={"extra": "ml"})
    assert response.status_code == 409
    body = response.json()
    assert body["code"] == "uninstall_consent_required"
    assert body["params"] == {"extra": "ml", "versions": 0, "current": 0, "projects": []}
    assert client.get("/api/jobs").json()["jobs"] == []


def test_the_removal_is_refused_in_an_external_environment(client):
    settings = client.app.state.settings
    managed_env(client)
    client.app.state.settings = replace(settings, ml_python=Path("elsewhere"))
    try:
        response = client.post("/api/ml/uninstall", json={"extra": "ml", "consent": True})
    finally:
        client.app.state.settings = settings
    assert (response.status_code, response.json()["code"]) == (409, "ml_env_external")


def test_the_removal_is_busy_while_an_ml_job_runs(client):
    managed_env(client)
    scheduler = client.app.state.scheduler
    release = threading.Event()
    busy = scheduler.submit("ml_train", lambda context: release.wait(WAIT) and {}, None, {}, lane="cpu")
    try:
        response = client.post("/api/ml/uninstall", json={"extra": "ml", "consent": True})
        assert (response.status_code, response.json()["code"]) == (409, "ml_env_busy")
    finally:
        release.set()
    scheduler.wait(busy.id, WAIT)


def test_the_removal_job_forgets_the_extra_and_carries_no_path(client, monkeypatch):
    monkeypatch.setattr(uninstall, "follow_pip", follow_ok)
    monkeypatch.setattr(uninstall, "stop_env_processes", lambda folder: 0)
    root = managed_env(client)
    families = {item["id"]: item for item in client.get("/api/families").json()["families"]}
    assert families["cls-finetune-timm"]["can_remove"] is True
    response = client.post("/api/ml/uninstall", json={"extra": "ml", "consent": True})
    assert response.status_code == 202
    job = wait_for_job(client, response.json()["id"])
    assert (job["kind"], job["state"], job["params"]) == ("ml_uninstall_extra", "done", {"extra": "ml"}), job
    assert str(root) not in str(job) and "secret" not in str(job)
    assert read_state(env_dir(root)).extras == ("onnx",)
    ml = next(item for item in client.get("/api/envs").json()["ml"]["extras"] if item["id"] == "ml")
    assert ml["removable"] is False


def test_a_server_python_offers_no_removal(client):
    families = client.get("/api/families").json()["families"]
    assert not any(item["can_remove"] for item in families)


@pytest.mark.parametrize(
    ("method", "url", "code"),
    [
        ("POST", "/api/envs/ml/rebuild", "ml_env_rebuild_consent_required"),
        ("DELETE", "/api/envs/ml", "ml_env_delete_consent_required"),
    ],
)
def test_rebuild_and_delete_need_consent(client, method, url, code):
    response = client.request(method, url, json={})
    assert (response.status_code, response.json()["code"]) == (409, code)
    assert client.get("/api/jobs").json()["jobs"] == []


def test_the_delete_job_goes_back_to_the_server_python(client, monkeypatch):
    monkeypatch.setattr(files, "stop_env_processes", lambda folder: 0)
    root = managed_env(client)
    response = client.request("DELETE", "/api/envs/ml", json={"consent": True})
    assert response.status_code == 202
    job = wait_for_job(client, response.json()["id"])
    assert (job["kind"], job["state"], job["params"]) == ("ml_env_delete", "done", {}), job
    assert not env_dir(root).exists() and str(root) not in str(job)
    assert client.get("/api/envs").json()["ml"]["kind"] == "server"


@pytest.mark.parametrize(
    ("method", "url", "body"),
    [
        ("POST", "/api/ml/uninstall", {"extra": "ml", "consent": True}),
        ("POST", "/api/envs/ml/rebuild", {"consent": True}),
        ("DELETE", "/api/envs/ml", {"consent": True}),
    ],
)
def test_the_changes_refuse_a_foreign_origin(client, method, url, body):
    response = client.request(method, url, json=body, headers={"Origin": "http://evil.example"})
    assert response.status_code == 403


def test_a_body_with_an_unknown_field_is_refused(client):
    for url in ("/api/envs/ml/create", "/api/envs/ml/rebuild", "/api/ml/install", "/api/ml/install-extra"):
        response = client.post(url, json={"consent": False, "family": "x", "extra": "x", "other": 1})
        assert response.status_code == 422, url
    assert client.post("/api/ml/uninstall", json={"extra": "onnx", "other": 1}).status_code == 422
