import os
import threading
import time
from dataclasses import replace
from pathlib import Path

from tests.conftest import write_fake_component

from continuous_learning.ml.catalog import extras, install
from continuous_learning.ml.catalog.components import Components
from continuous_learning.ml.envs import envs
from continuous_learning.ml.envs.devices import Device, Probe
from continuous_learning.web.api.system import ml_api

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
    assert body["lanes"] == ["light", "scan"]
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
    dinov2 = next(item for item in families if item["id"] == "cls-memory-dinov2")
    assert {variant["weights"]["component"] for variant in dinov2["variants"]} == {"dinov2"}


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


def test_an_ml_python_that_does_not_answer(client, tmp_path):
    devices = client.app.state.devices
    devices.python = tmp_path / "python.exe"
    body = client.get("/api/devices?refresh=true").json()
    assert body["ml_python"]["ok"] is False
    assert body["ml_python"]["error_code"] == "ml_python_unavailable"
    assert [device["id"] for device in body["devices"]] == ["cpu"]
    family = client.get("/api/families").json()["families"][0]
    assert family["status"] == "needs_extra"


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
        self.pid = os.getpid()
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
    assert pip.commands[0][1:4] == ["-m", "pip", "install"] and "torch>=2.8,<2.17" in pip.commands[0]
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


def test_the_onnx_extra_of_the_export_installs_by_the_standalone_route(client, monkeypatch):
    pip = without_sam(client, monkeypatch)
    client.app.state.devices.modules = dict(MODULES, onnx=None, onnxruntime=None)
    response = client.post("/api/ml/install-extra", json={"extra": "onnx", "consent": True})
    assert response.status_code == 202 and response.json()["params"] == {"extra": "onnx"}
    assert poll(client, response.json()["id"], {"done", "failed"})["kind"] == "ml_install_extra"
    assert {"onnx>=1.17", "onnxruntime>=1.17"} <= set(pip.commands[0])


def test_the_families_read_the_weights_on_disk_once_until_a_job_ends(client, monkeypatch):
    calls = []
    read = ml_api.variant_weights
    monkeypatch.setattr(ml_api, "variant_weights", lambda *args: calls.append(args) or read(*args))
    first = client.get("/api/families").json()
    read_once = len(calls)
    assert read_once > 0
    assert client.get("/api/families").json() == first
    assert client.get("/api/families?functionality=classification").status_code == 200
    assert len(calls) == read_once
    client.app.state.scheduler.finished.call(None)  # a download, a removal or an install ended
    assert client.get("/api/families").json() == first
    assert len(calls) == 2 * read_once


WEIGHTS = {
    "file": "model.bin",
    "repo": "org/net",
    "revision": "a" * 40,
    "sha256": "b" * 64,
    "bytes": 1234,
    "licence": "Apache-2.0",
}


def test_a_variant_without_weights_or_with_an_unknown_component_has_nothing_to_download(tmp_path):
    components = Components((write_fake_component(tmp_path / "components"),))
    root = tmp_path / "workspace"
    assert ml_api.variant_weights(root, components, {"component_variant": "fakenet:tiny"}) is None
    assert ml_api.variant_weights(root, components, {"component_variant": "nothing:tiny"}) is None
    assert ml_api.variant_weights(root, components, {"id": "tiny"}) is None
    assert ml_api.variant_weights(root, components, {"id": "tiny"}, "fakenet") is None


def test_parts_that_are_unknown_or_have_no_weights_have_nothing_to_download(tmp_path):
    components = Components((write_fake_component(tmp_path / "components"),))
    root = tmp_path / "workspace"
    assert ml_api.parts_weights(root, components, {"component_variants": ["nothing:tiny"]}) is None
    assert ml_api.parts_weights(root, components, {"component_variants": ["fakenet:tiny"]}) is None


def test_weights_not_yet_downloaded_are_told_without_their_size_and_not_cached(tmp_path):
    components = Components((write_fake_component(tmp_path / "components", WEIGHTS),))
    found = ml_api.variant_weights(tmp_path / "workspace", components, {"component_variant": "fakenet:tiny"})
    assert found is not None and found["cached"] is False and "mb" not in found
    assert (found["component"], found["variant"]) == ("fakenet", "tiny")
