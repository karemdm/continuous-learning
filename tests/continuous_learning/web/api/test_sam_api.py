import sys
from pathlib import Path

from continuous_learning.ml.devices import Probe, core_cpu
from continuous_learning.ml.sam_cache import SamCache


def probe(client, monkeypatch, modules):
    answer = Probe(python=str(Path(sys.executable)), ok=True, devices=(core_cpu(),), modules=modules)
    monkeypatch.setattr(client.app.state.devices, "get", lambda refresh=False: answer)


def test_the_state_lists_the_variants_the_install_command_and_the_cache(client, monkeypatch):
    probe(client, monkeypatch, {"torch": True})
    root = client.app.state.projects.workspace.root
    SamCache(root, "sam21", "tiny").fetch("img", lambda image_id, target: target.write_bytes(b"x" * 10))
    body = client.get("/api/ml/sam").json()
    assert body["component"] == "sam21" and body["licence"]["code"] == "Apache-2.0"
    assert body["installed"] is False and body["missing"] == ["sam2"]
    assert body["install"] == 'pip install "continuous-learning[sam]"'
    assert [item["id"] for item in body["variants"]] == ["tiny", "small", "base_plus", "large"]
    tiny = body["variants"][0]
    assert (tiny["cached"], tiny["licence"], tiny["embeddings"], tiny["embeddings_bytes"]) == (
        False,
        "Apache-2.0",
        1,
        10,
    )
    assert tiny["location"].endswith(".pt") and tiny["bytes"] == 156008466 and body["cache_bytes"] == 10
    probe(client, monkeypatch, {"torch": True, "sam2": True})
    assert client.get("/api/ml/sam").json()["installed"] is True
    assert client.get("/api/ml/sam?precision=f8").json()["code"] == "invalid_request"


def test_encode_is_refused_before_queueing(client, monkeypatch):
    probe(client, monkeypatch, {"torch": True})
    project = client.post("/api/projects", json={"name": "P"}).json()["id"]
    assert client.post("/api/projects/p9999/ml/sam/encode", json={}).status_code == 404
    assert client.post(f"/api/projects/{project}/ml/sam/encode", json={"precision": "f8"}).json()["code"] == (
        "invalid_request"
    )
    missing = client.post(f"/api/projects/{project}/ml/sam/encode", json={})
    assert missing.status_code == 409 and missing.json()["code"] == "component_not_installed"
    assert missing.json()["params"]["extra"] == "sam"


def test_encode_asks_for_the_consent_before_a_download(client, monkeypatch):
    probe(client, monkeypatch, {"torch": True, "sam2": True})
    project = client.post("/api/projects", json={"name": "P"}).json()["id"]
    refused = client.post(f"/api/projects/{project}/ml/sam/encode", json={})
    assert refused.status_code == 409 and refused.json()["code"] == "weights_consent_required"
    assert refused.json()["params"]["licence"] == "Apache-2.0" and refused.json()["params"]["mb"] == 156
