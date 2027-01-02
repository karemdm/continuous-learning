"""Tests of the route of the box suggestions from a text per class."""

import sys
import threading
from pathlib import Path

import pytest

from continuous_learning.ml.detection import text_prompt
from continuous_learning.ml.envs.devices import Probe, core_cpu

WAIT = 10
MODULES = {"torch": "2", "transformers": "5"}
GATE = threading.Event()


@pytest.fixture
def boxes(client, pid, monkeypatch):
    """Add the detection type with the classes Cat and Dog (c003, c004); give the URL of the route."""
    probe = Probe(python=str(Path(sys.executable)), ok=True, devices=(core_cpu(),), modules=MODULES)
    monkeypatch.setattr(client.app.state.devices, "get", lambda refresh=False: probe)
    assert client.post(f"/api/projects/{pid}/types", json={"type": "detection"}).status_code == 201
    for name in ("Cat", "Dog"):
        client.post(f"/api/projects/{pid}/types/detection/classes", json={"name": name})
    return f"/api/projects/{pid}/types/detection/suggestions/text"


def held_job(*args):
    """Stand in for the job (no download, no worker) and stay running until the test ends."""
    GATE.wait(WAIT)
    return {"status": "done"}


@pytest.fixture
def held(monkeypatch):
    GATE.clear()
    monkeypatch.setattr(text_prompt, "run_text_prompt", held_job)
    yield
    GATE.set()


def test_with_consent_the_job_is_queued_and_only_the_same_ask_follows_it(client, ids, boxes, held):
    body = {"image_ids": ids[:2], "texts": {"c003": "a cat", "c004": ""}, "consent": True}
    first = client.post(boxes, json=body)
    assert first.status_code == 202 and first.json()["kind"] == "text_prompt"
    shown = first.json()["params"]
    assert shown.pop("work")
    assert shown == {"type": "detection", "variant": "base", "device": "cpu", "images": 2}
    assert client.post(boxes, json=body).json()["id"] == first.json()["id"]
    other = {"image_ids": ids[2:4], "texts": {"c003": "", "c004": "a dog"}, "consent": True}
    assert client.post(boxes, json=other).json()["id"] != first.json()["id"]


def test_a_request_is_refused_before_anything_is_queued(client, pid, ids, boxes):
    refused = client.post(boxes, json={"image_ids": ids[:1], "texts": {"c003": "a cat"}})
    assert refused.status_code == 409 and refused.json()["code"] == "weights_consent_required"
    assert client.post(boxes, json={"image_ids": [], "texts": {"c003": "a cat"}}).status_code == 422
    unknown = client.post(boxes, json={"image_ids": ids[:1], "texts": {"c001": "a rose"}, "consent": True})
    assert unknown.status_code == 422 and unknown.json()["code"] == "invalid_request"
    wrong = f"/api/projects/{pid}/types/classification/suggestions/text"
    assert client.post(wrong, json={"image_ids": ids[:1], "texts": {"c001": "a rose"}}).status_code == 422
    missing = "/api/projects/p9999/types/detection/suggestions/text"
    assert client.post(missing, json={"image_ids": ids[:1], "texts": {"c003": "a cat"}}).status_code == 404
