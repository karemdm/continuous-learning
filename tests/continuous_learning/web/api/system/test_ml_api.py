import threading
import time
from dataclasses import replace
from pathlib import Path

from continuous_learning.ml.catalog import extras, install
from continuous_learning.ml.envs import envs
from continuous_learning.ml.envs.devices import Device, Probe

WAIT = 30


def poll(client, job_id, states):
    deadline = time.monotonic() + WAIT
    while time.monotonic() < deadline:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["state"] in states:
            return job
        time.sleep(0.02)
    raise AssertionError(f"job {job_id} never reached {states}")


def make_project(client):
    return client.post("/api/projects", json={"name": "P"}).json()["id"]


def test_devices_lists_the_ml_python_and_at_least_the_cpu(client):
    body = client.get("/api/devices").json()
    assert body["ml_python"]["ok"] is True
    assert body["ml_python"]["error_code"] is None
    assert body["devices"][-1]["id"] == "cpu" and "short_name" in body["devices"][-1]
    assert body["auto"] == body["devices"][0]["id"]
    assert body["lanes"] == ["light"]
    assert client.get("/api/devices?refresh=true").status_code == 200


def test_families_say_for_each_variant_whether_its_weights_are_on_this_computer(client):
    families = client.get("/api/families").json()["families"]
    finetune = next(item for item in families if item["id"] == "cls-finetune-timm")
    weights = [variant["weights"] for variant in finetune["variants"]]
    assert any(item is not None for item in weights)
    for item in weights:
        if item is not None:
            assert item["cached"] is False and item["bytes"] > 0 and item["licence"]
            assert item["component"] and item["variant"]
    fake = next(item for item in families if item["id"] == "fake-memory")
    assert all(variant["weights"] is None for variant in fake["variants"])
    siglip = next(item for item in families if item["id"] == "cls-memory-siglip2")
    assert siglip["approach"] == "memory" and siglip["functionality"] == "classification"
    (variant,) = siglip["variants"]
    assert (variant["weights"]["component"], variant["weights"]["variant"]) == ("siglip2", "vitb16")
    assert variant["weights"]["licence"] == "Apache-2.0" and variant["weights"]["cached"] is False
    timm = next(item for item in families if item["id"] == "cls-memory-timm")
    assert [(item["weights"]["component"], item["weights"]["variant"]) for item in timm["variants"]] == [
        ("convnext", "tiny"),
        ("efficientnet", "b0"),
    ]
    assert timm["defaults"]["cpu"]["variant"] == "convnext-t"


def test_families_lists_the_fake_family_with_its_schema(client):
    body = client.get("/api/families?functionality=classification").json()
    family = next(item for item in body["families"] if item["id"] == "fake-memory")
    assert family["status"] == "installed"
    assert family["status"] == "installed" and family["provides_scores"] is False
    assert family["recommended_device"]
    assert body["damaged"] == []
    detection = client.get("/api/families?functionality=detection").json()["families"]
    assert [item["id"] for item in detection] == [
        "det-derived-regions",
        "det-finetune-deimv2",
        "det-finetune-dfine",
        "det-finetune-rfdetr",
        "det-matching-ntt",
        "det-matching-owlv2",
        "fake-detect",
    ]
    assert len(client.get("/api/families").json()["families"]) >= 1
    assert body["test_families"] is False  # the screens hide them unless CONTINUOUS_LEARNING_TEST_FAMILIES
    finetune = next(item for item in body["families"] if item["id"] == "cls-finetune-timm")
    assert finetune["approach"] == "finetune" and finetune["devices"]["cpu"] == "slow"
    assert finetune["defaults"]["cpu"]["variant"] == "efficientnet-b0"
    assert finetune["defaults"]["cuda"]["variant"] == "dinov2-s"
    assert (
        finetune["defaults"]["cpu"]["params"]["epochs"],
        finetune["defaults"]["cuda"]["params"]["epochs"],
    ) == (
        12,
        30,
    )


def test_an_unknown_functionality_is_refused(client):
    response = client.get("/api/families?functionality=poetry")
    assert response.status_code == 422
    assert response.json()["code"] == "invalid_request"


def test_the_self_check_runs_as_a_job_end_to_end(client):
    project = make_project(client)
    response = client.post(f"/api/projects/{project}/ml/self-check", json={})
    assert response.status_code == 202
    job = response.json()
    assert job["kind"] == "ml_self_check" and job["device"] == job["lane"] and job["project"] == project
    done = poll(client, job["id"], {"done", "failed"})
    assert done["state"] == "done", done
    assert done["result"]["ok"] is True
    assert job["device"] in client.get("/api/devices").json()["lanes"]


def test_a_self_check_can_be_cancelled_through_the_api(client):
    project = make_project(client)
    body = {"device": "cpu", "params": {"delay_ms": 300}}
    job = client.post(f"/api/projects/{project}/ml/self-check", json=body).json()
    poll(client, job["id"], {"running"})
    assert client.post(f"/api/jobs/{job['id']}/cancel").status_code == 200
    assert poll(client, job["id"], {"cancelled", "done", "failed"})["state"] == "cancelled"


def test_self_check_refusals(client):
    project = make_project(client)
    cases = [
        ({"family": "cls-memory-none"}, 404, "family_not_found"),
        ({"device": "cuda:9"}, 409, "device_unavailable"),
        ({"params": {"dim": 0}}, 422, "family_params_invalid"),
    ]
    for body, status, code in cases:
        response = client.post(f"/api/projects/{project}/ml/self-check", json=body)
        assert (response.status_code, response.json()["code"]) == (status, code)
    response = client.post("/api/projects/p9999/ml/self-check", json={})
    assert response.json()["code"] == "project_not_found"


def test_an_ml_python_that_does_not_answer(client, tmp_path):
    devices = client.app.state.devices
    devices.python = tmp_path / "python.exe"
    body = client.get("/api/devices?refresh=true").json()
    assert body["ml_python"]["ok"] is False
    assert body["ml_python"]["error_code"] == "ml_python_unavailable"
    assert [device["id"] for device in body["devices"]] == ["cpu"]
    family = client.get("/api/families").json()["families"][0]
    assert family["status"] == "needs_extra"
    project = make_project(client)
    response = client.post(f"/api/projects/{project}/ml/self-check", json={})
    assert (response.status_code, response.json()["code"]) == (503, "ml_python_unavailable")


def test_the_families_say_when_the_screens_offer_the_test_families(client):
    settings = client.app.state.settings
    client.app.state.settings = replace(settings, test_families=True)
    try:
        assert client.get("/api/families").json()["test_families"] is True
    finally:
        client.app.state.settings = settings


def test_a_variant_of_two_components_reports_their_weights_as_one_entry(client):
    families = client.get("/api/families?functionality=detection").json()["families"]
    matching = next(item for item in families if item["id"] == "det-matching-ntt")
    tiny = next(variant for variant in matching["variants"] if variant["id"] == "tiny-vits14")
    weights = tiny["weights"]
    assert (weights["component"], weights["variant"]) == ("sam21 + dinov2", "tiny + vits14")
    assert weights["cached"] is False and weights["licence"] == "Apache-2.0"
    assert weights["bytes"] == 156008466 + 88240510


MODULES = {"torch": "2.5", "timm": "1.0", "numpy": "2.0"}


class Probes:
    """A device probe whose ML Python lacks ``sam2`` until it is asked again."""

    def __init__(self):
        self.python = Path("ml-python")
        self.modules = dict(MODULES, sam2=None)

    def get(self, refresh=False):
        if refresh:
            self.modules = dict(MODULES, sam2="1.0")
        return Probe(
            python="ml-python", ok=True, devices=(Device("cpu", "cpu", "x", None, 4),), modules=self.modules
        )


class Pip:
    """A stand-in for ``subprocess.Popen`` that installs nothing."""

    def __init__(self):
        self.commands = []
        self.stdout = iter(["Collecting torch\n"])

    def __call__(self, command, **options):
        self.commands.append(command)
        return self

    def wait(self, timeout=None):
        self.returncode = 0
        return 0


def without_sam(client, monkeypatch, known=True):
    client.app.state.devices = Probes()
    pip = Pip()
    monkeypatch.setattr(install.subprocess, "Popen", pip)
    monkeypatch.setattr(envs, "can_receive_packages", lambda python: True)
    if not known:
        monkeypatch.delitem(extras.EXTRA_REQUIREMENTS, "sam")
    return pip


def matching(client):
    families = client.get("/api/families?functionality=detection").json()["families"]
    return next(item for item in families if item["id"] == "det-matching-ntt")


def test_the_family_that_needs_the_sam_extra_says_how_to_install_it(client, monkeypatch):
    without_sam(client, monkeypatch)
    family = matching(client)
    assert (family["status"], family["missing"], family["extra"]) == ("needs_extra", ["sam2"], "sam")
    assert family["can_install"] is True and "install_command" not in family
    monkeypatch.delitem(extras.EXTRA_REQUIREMENTS, "sam")
    family = matching(client)
    assert family["can_install"] is False
    fake = next(
        item for item in client.get("/api/families").json()["families"] if item["id"] == "fake-memory"
    )
    assert fake["can_install"] is False


def test_installing_the_extra_runs_a_job_and_the_family_becomes_usable(client, monkeypatch):
    pip = without_sam(client, monkeypatch)
    response = client.post("/api/ml/install", json={"family": "det-matching-ntt", "consent": True})
    assert response.status_code == 202
    job = poll(client, response.json()["id"], {"done", "failed"})
    assert job["state"] == "done", job["error_code"]
    assert (job["kind"], job["device"], job["project"], job["result"]["installed"]) == (
        "ml_install_extra",
        "cpu",
        None,
        True,
    )
    assert pip.commands[0][1:4] == ["-m", "pip", "install"] and "torch>=2.5.1" in pip.commands[0]
    family = matching(client)
    assert (family["status"], family["can_install"]) == ("installed", False)


def test_installing_needs_the_consent(client, monkeypatch):
    pip = without_sam(client, monkeypatch)
    for body in ({"family": "det-matching-ntt"}, {"family": "det-matching-ntt", "consent": False}):
        response = client.post("/api/ml/install", json=body)
        assert (response.status_code, response.json()["code"]) == (409, "install_consent_required")
        assert response.json()["params"] == {"extra": "sam", "licence": "Apache-2.0"}
    assert pip.commands == []


def test_installing_that_the_app_cannot_run_points_to_the_guide(client, monkeypatch):
    without_sam(client, monkeypatch, known=False)
    response = client.post("/api/ml/install", json={"family": "det-matching-ntt", "consent": True})
    body = response.json()
    assert (response.status_code, body["code"]) == (409, "extra_install_unavailable")
    assert "README" in body["detail"] and "pip" not in body["detail"]


def test_installing_a_family_that_needs_nothing_or_does_not_exist_is_refused(client, monkeypatch):
    without_sam(client, monkeypatch)
    cases = [("fake-memory", 422, "invalid_request"), ("nothing", 404, "family_not_found")]
    for family, status, code in cases:
        response = client.post("/api/ml/install", json={"family": family, "consent": True})
        assert (response.status_code, response.json()["code"]) == (status, code)


def test_installing_while_another_ml_job_runs_is_busy(client, monkeypatch):
    pip = without_sam(client, monkeypatch)
    release = threading.Event()
    busy = client.app.state.scheduler.submit(
        "ml_train", lambda context: release.wait(WAIT) and {}, lane="cuda:0"
    )
    try:
        response = client.post("/api/ml/install", json={"family": "det-matching-ntt", "consent": True})
        assert (response.status_code, response.json()["code"]) == (409, "ml_env_busy")
        assert pip.commands == []
    finally:
        release.set()
        client.app.state.scheduler.wait(busy.id, WAIT)


def test_a_standalone_extra_installs_by_its_own_route_and_asks_for_consent(client, monkeypatch):
    pip = without_sam(client, monkeypatch)
    client.app.state.devices.modules = dict(MODULES, umap=None)
    refused = client.post("/api/ml/install-extra", json={"extra": "umap"})
    assert (refused.status_code, refused.json()["code"]) == (409, "install_consent_required")
    unknown = client.post("/api/ml/install-extra", json={"extra": "sam", "consent": True})
    assert (unknown.status_code, unknown.json()["code"]) == (422, "invalid_request")
    assert pip.commands == []
    response = client.post("/api/ml/install-extra", json={"extra": "umap", "consent": True})
    assert response.status_code == 202 and response.json()["params"] == {"extra": "umap"}
    assert poll(client, response.json()["id"], {"done", "failed"})["kind"] == "ml_install_extra"
    assert "umap-learn>=0.5" in pip.commands[0]
