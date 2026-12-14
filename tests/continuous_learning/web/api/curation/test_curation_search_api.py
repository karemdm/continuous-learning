"""Tests of the routes of the image search by text."""

import sys
import threading
from pathlib import Path

import numpy as np
import pytest

from continuous_learning.ml.catalog.components import Components
from continuous_learning.ml.embeddings.embeddings import EmbeddingStore
from continuous_learning.ml.envs.devices import Probe, core_cpu
from continuous_learning.ml.search import text_job
from continuous_learning.ml.search.text_cache import write_text_vector
from continuous_learning.ml.search.text_report import choose_backbone
from continuous_learning.ml.search.towers import default_towers

WAIT = 10
MODULES = {"torch": "2", "timm": "1", "open_clip": "3", "transformers": "5"}


@pytest.fixture
def pid(client, monkeypatch):
    probe = Probe(python=str(Path(sys.executable)), ok=True, devices=(core_cpu(),), modules=MODULES)
    monkeypatch.setattr(client.app.state.devices, "get", lambda refresh=False: probe)
    return client.post("/api/projects", json={"name": "Photos"}).json()["id"]


GATE = threading.Event()


def held_job(*args):
    """Stand in for the job (no download, no worker) and stay running until the test ends."""
    GATE.wait(WAIT)
    return {"status": "done"}


@pytest.fixture
def held(monkeypatch):
    GATE.clear()
    monkeypatch.setattr(text_job, "run_text_search", held_job)
    yield
    GATE.set()


@pytest.fixture
def ids(client, pid, tmp_path, make_image):
    folder = tmp_path / "photos"
    for number in range(3):
        make_image(folder / f"{number}.jpg", seed=number, size=(80, 60))
    queued = client.post(f"/api/projects/{pid}/images/import-folder", json={"path": str(folder)}).json()
    client.app.state.scheduler.wait(queued["id"], WAIT)
    return [item["id"] for item in client.get(f"/api/projects/{pid}/images").json()["items"]]


def test_the_options_list_the_image_text_backbones(client, pid, ids):
    data = client.get(f"/api/projects/{pid}/search/text/options").json()
    assert data["default"] == "siglip2"
    assert [option["component"] for option in data["options"]] == ["siglip2", "pe", "tips"]
    assert all(option["images"] == 3 and option["embedded"] == 0 for option in data["options"])
    assert client.get("/api/projects/p9999/search/text/options").status_code == 404


def test_a_search_says_what_is_missing_and_refuses_bad_requests(client, pid, ids):
    url = f"/api/projects/{pid}/search/text"
    data = client.get(url, params={"query": "a rose"}).json()
    assert data["ready"] is False and data["reason"] == "not_embedded" and data["component"] == "siglip2"
    assert client.get(url, params={"query": "  "}).status_code == 422
    assert client.post(url, json={"query": ""}).json()["code"] == "invalid_request"
    assert client.post(url, json={"query": "x" * 201}).status_code == 422
    assert (
        client.post(url, json={"query": "rose", "component": "dinov2"}).json()["code"]
        == "component_not_found"
    )
    refused = client.post(url, json={"query": "rose", "component": "pe"})
    assert refused.status_code == 409 and refused.json()["code"] == "weights_consent_required"
    assert client.post("/api/projects/p9999/search/text", json={"query": "rose"}).status_code == 404


def test_with_consent_the_job_is_queued_and_a_second_ask_follows_it(client, pid, ids, held):
    url = f"/api/projects/{pid}/search/text"
    first = client.post(url, json={"query": "A rose", "component": "tips", "consent": True}).json()
    assert first["ready"] is False and first["job"]["kind"] == "text_search"
    assert first["job"]["params"]["query"] == "a rose" and first["job"]["params"]["variant"] == "tipsv1-s14"
    again = client.post(url, json={"query": "a  rose", "component": "tips", "consent": True}).json()
    assert again["job"]["id"] == first["job"]["id"]


def test_a_ready_search_ranks_the_images_without_queuing_anything(client, pid, ids):
    root = client.app.state.scheduler.workspace.root
    chosen = choose_backbone(Components(), default_towers(), "siglip2", None, "cpu")
    vectors = np.eye(3, 768, dtype=np.float32)
    EmbeddingStore(root, chosen.extractor.fingerprint).add(ids, vectors)
    write_text_vector(root, chosen.tower, "a rose", vectors[2], None)
    data = client.post(f"/api/projects/{pid}/search/text", json={"query": "A rose", "limit": 2}).json()
    assert data["ready"] is True and data["job"] is None and data["count"] == 3
    assert [item["id"] for item in data["results"]] == [ids[2], ids[0]]
    assert data["results"][0]["score"] == 1.0
    options = client.get(f"/api/projects/{pid}/search/text/options").json()
    assert options["options"][0]["embedded"] == 3
