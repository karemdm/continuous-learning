import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from tests.continuous_learning.ml.search.conftest import backbone

from continuous_learning.core.errors_ml import ComponentNotInstalled, WeightsConsentRequired
from continuous_learning.core.queue_file import QUEUE_FILE, read_queue
from continuous_learning.ml.catalog.components import Components
from continuous_learning.ml.envs.devices import Probe, core_cpu
from continuous_learning.ml.search import text_job
from continuous_learning.ml.search.text_cache import read_head, read_text_vector
from continuous_learning.ml.search.text_job import TEXT_SEARCH, run_text_search, submit_text_search, text_spec
from continuous_learning.ml.search.towers import default_towers

MODULES = {"torch": "2", "timm": "1", "open_clip": "3", "transformers": "5"}


class Context:
    job_id = "j0001"

    def __init__(self):
        self.stopped = False

    def cancelled(self):
        return self.stopped

    def progress(self, *args, **kwargs):
        pass


def world(tmp_path):
    root = tmp_path / "ws"
    root.mkdir()
    return SimpleNamespace(
        projects=SimpleNamespace(workspace=SimpleNamespace(root=root), get=lambda _p: None)
    )


class FakeWorker:
    """Writes what the text worker writes, and keeps the specs it got."""

    def __init__(self, head):
        self.head = head
        self.specs = []

    def __call__(self, python, spec, folder, context):
        np.save(spec["inputs"]["vectors"], np.ones((1, 512), dtype=np.float32) / np.sqrt(512))
        if self.head:
            np.save(spec["inputs"]["head"], np.eye(512, 384, dtype=np.float32))
        self.specs.append(spec)
        return SimpleNamespace(cancelled=False)


def stopped_download(*args):
    raise text_job.DownloadCancelled


def test_the_spec_names_the_loader_the_files_and_the_text(tmp_path):
    tower = backbone("siglip2").tower
    spec = text_spec("j1", tower, "cpu", [Path("ckpt"), Path("tok")], "a rose", tmp_path)
    assert spec["op"] == "encode_text" and spec["worker"].endswith("text_tower.py")
    assert spec["component"] == {
        "loader": "open_clip",
        "model": "ViT-B-16-SigLIP2",
        "context": 64,
        "weights": "ckpt",
        "tokenizer": "tok",
    }
    assert spec["inputs"]["texts"] == ["a rose"] and spec["threads"] >= 1
    assert (
        text_spec("j1", backbone().tower, "cuda:0", [None], "x", tmp_path)["component"]["tokenizer"] is None
    )


def test_the_job_embeds_with_the_embed_code_then_encodes_the_text_once(tmp_path, monkeypatch):
    images = world(tmp_path)
    chosen = backbone()
    embeds = []
    monkeypatch.setattr(
        text_job, "run_embed", lambda *args: embeds.append(args) or {"embedded": 3, "cancelled": False}
    )
    monkeypatch.setattr(text_job, "ensure_weights", lambda root, c, v, *rest: tmp_path / v.id)
    worker = FakeWorker(head=True)
    monkeypatch.setattr(text_job, "run_worker", worker)
    run = (images, Components(), Path("py"), "p1", chosen, "cpu", True, "a rose", Context())
    result = run_text_search(*run)
    assert result == {
        "status": "done",
        "component": "pe",
        "variant": "vit-s384",
        "query": "a rose",
        "embedded": 3,
        "encoded": True,
    }
    assert embeds[0][3] is chosen.extractor  # the extractor of the stored embeddings, not a new one
    root = images.projects.workspace.root
    assert read_text_vector(root, chosen.tower, "a rose").shape == (512,)
    assert read_head(root, chosen.tower).shape == (512, 384)
    assert worker.specs[0]["component"]["weights"].endswith("vit-s384-text")
    assert run_text_search(*run)["encoded"] is False and len(worker.specs) == 1  # the text is cached
    assert not (root / "runs").exists() or not any((root / "runs").iterdir())


def test_a_cancel_stops_the_job_before_the_text(tmp_path, monkeypatch):
    images = world(tmp_path)
    chosen = backbone()
    monkeypatch.setattr(text_job, "run_embed", lambda *args: {"embedded": 1, "cancelled": True})
    worker = FakeWorker(head=False)
    monkeypatch.setattr(text_job, "run_worker", worker)
    run = (images, Components(), Path("py"), "p1", chosen, "cpu", True, "a rose", Context())
    assert run_text_search(*run)["status"] == "cancelled" and worker.specs == []
    monkeypatch.setattr(text_job, "run_embed", lambda *args: {"embedded": 0, "cancelled": False})
    monkeypatch.setattr(text_job, "ensure_weights", stopped_download)
    assert run_text_search(*run)["status"] == "cancelled"
    monkeypatch.setattr(text_job, "ensure_weights", lambda *args: None)
    monkeypatch.setattr(text_job, "run_worker", lambda *args: SimpleNamespace(cancelled=True))
    assert run_text_search(*run)["status"] == "cancelled"
    assert read_text_vector(images.projects.workspace.root, chosen.tower, "a rose") is None


def devices(modules):
    probe = Probe(python=str(Path(sys.executable)), ok=True, devices=(core_cpu(),), modules=modules)
    return SimpleNamespace(get=lambda: probe, python=Path(sys.executable))


def test_submit_asks_consent_checks_the_modules_and_two_searches_at_once_queue_one_job(
    tmp_path, idle_queue, at_once
):
    images = world(tmp_path)
    towers = default_towers()
    with pytest.raises(WeightsConsentRequired) as refused:
        submit_text_search(idle_queue, images, Components(), devices(MODULES), towers, "p1", "rose", "pe")
    assert refused.value.params["bytes"] == 95147760 + 348787644
    assert (
        refused.value.params["component"] == "pe"
        and refused.value.params["variant"] == "vit-s384 + vit-s384-text"
    )
    with pytest.raises(ComponentNotInstalled) as missing:
        bare = devices({"torch": "2", "timm": "1"})
        submit_text_search(
            idle_queue, images, Components(), bare, towers, "p1", "rose", "siglip2", consent=True
        )
    assert missing.value.params["extra"] == "openclip"
    call = partial(
        submit_text_search,
        idle_queue,
        images,
        Components(),
        devices(MODULES),
        towers,
        "p1",
        " A  Rose",
        "pe",
        consent=True,
    )
    jobs = at_once(idle_queue, call)
    assert len(jobs) == 2 and jobs[0].id == jobs[1].id
    (job,) = idle_queue.list("p1")
    assert (job.kind, job.lane) == (TEXT_SEARCH, "cpu")
    assert job.params["query"] == "a rose" and job.params["component"] == "pe"
    assert job.params["variant"] == "vit-s384"


def test_a_waiting_text_search_is_made_again_after_a_restart_with_the_towers_of_the_app(tmp_path, idle_queue):
    images = world(tmp_path)
    ask = partial(submit_text_search, idle_queue, images, Components(), devices(MODULES), default_towers())
    job = ask("p1", " A  Rose", "pe", consent=True)
    resume = read_queue(idle_queue.workspace.root / QUEUE_FILE)[0][job.id].resume
    assert resume is not None and resume.name == text_job.RESUME_TEXT
    assert resume.args == {
        "project_id": "p1",
        "query": "a rose",
        "component_id": "pe",
        "variant_id": "vit-s384",
        "device": "cpu",
        "consent": True,
    }
    again = text_job.resume_text_search(idle_queue, images, Components(), devices(MODULES), **resume.args)
    assert again.id == job.id
