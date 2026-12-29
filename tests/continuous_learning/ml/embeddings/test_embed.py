import json
import sys
import threading
from functools import partial
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from continuous_learning.core.errors_ml import (
    ComponentNotFound,
    DeviceUnavailable,
    WeightsConsentRequired,
    WorkerProtocol,
)
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.groups import load_groups
from continuous_learning.data.media.images import Images
from continuous_learning.ml.catalog.components import Components
from continuous_learning.ml.core.protocol import Message
from continuous_learning.ml.core.run_folder import run_dir
from continuous_learning.ml.core.runner import Limits
from continuous_learning.ml.curation.findings import read_findings
from continuous_learning.ml.curation.map_store import INSTANT, read_map
from continuous_learning.ml.embeddings.embed import (
    CachedCounted,
    SegmentSink,
    build_spec,
    choose_extractor,
    project_inputs,
    submit_embed,
)
from continuous_learning.ml.embeddings.embeddings import EmbeddingStore
from continuous_learning.ml.envs.devices import DeviceProbe, best_device
from continuous_learning.projects.image_records import Candidate
from continuous_learning.projects.projects import Projects

WAIT = 60
FAST = Limits(heartbeat=20.0, cancel_grace=5.0, exit_grace=5.0, poll=0.02)


@pytest.fixture
def stack(tmp_path, fake_components):
    with Workspace.open(tmp_path / "ws") as workspace:
        projects = Projects(workspace)
        images = Images(projects)
        scheduler = Scheduler(workspace)
        scheduler.start()
        devices = DeviceProbe(Path(sys.executable), [])
        yield scheduler, images, fake_components, devices, projects.create("Tiles").id
        scheduler.shutdown()


def add_images(images, project, folder, make_image, count, start=0):
    paths = [make_image(folder / f"{n}.jpg", seed=n, size=(60, 40)) for n in range(start, start + count)]
    candidates = [Candidate(path, path.name, str(folder)) for path in paths]
    images.ingest(project, candidates, lambda *_: None, lambda: False)


def embed(stack, **options):
    scheduler, images, components, devices, project = stack
    job = submit_embed(scheduler, images, components, devices, project, "fakenet", limits=FAST, **options)
    return scheduler.wait(job.id, WAIT)


def test_the_job_embeds_only_what_is_missing_and_groups_the_project(stack, tmp_path, make_image):
    scheduler, images, components, devices, project = stack
    add_images(images, project, tmp_path / "src", make_image, 5)
    done = embed(stack)
    assert done.state == "done", (done.error_code, done.error_params)
    assert (done.kind, done.lane) == ("ml_embed", best_device(devices.get()))  # cuda:0 with a GPU
    result = done.result
    assert (result["images"], result["missing"], result["embedded"], result["cancelled"]) == (5, 5, 5, False)
    assert result["groups"]["images"] == 5
    store = EmbeddingStore(scheduler.workspace.root, result["extractor_fp"])
    assert store.stats().vectors == 5 and store.description()["component"] == "fakenet"
    assert load_groups(images.projects.path_of(project)).extractor_fp == result["extractor_fp"]
    findings = read_findings(images.projects.path_of(project))  # the findings of Curation, from the same run
    assert findings is not None and findings.extractor_fp == result["extractor_fp"]
    assert not run_dir(scheduler.workspace.root, done.id).exists()
    add_images(images, project, tmp_path / "src", make_image, 2, start=5)
    again = embed(stack).result
    assert (again["missing"], again["embedded"]) == (2, 2)
    nothing = embed(stack).result
    assert (nothing["missing"], nothing["embedded"]) == (0, 0) and nothing["groups"]["images"] == 7


class Recorded:
    def __init__(self):
        self.lines = []

    def progress(self, done, total, unit="items", phase=None, kept=0):
        self.lines.append((done, total, unit, phase, kept))

    def cancelled(self):
        return False


def test_the_images_already_embedded_count_as_done_and_kept_in_a_step_that_counts_images():
    seen = Recorded()
    counted = CachedCounted(seen, 5)
    counted.progress(1, 2, "items", "embed")
    counted.progress(0, 0, "items", "load")
    counted.progress(10, 40, "bytes", "download")
    assert seen.lines == [
        (6, 7, "items", "embed", 5),
        (0, 0, "items", "load", 0),
        (10, 40, "bytes", "download", 0),
    ]
    assert not counted.cancelled()


def test_the_job_stores_the_instant_layout_of_the_map_so_a_request_does_not_cluster(
    stack, tmp_path, make_image
):
    scheduler, images, components, devices, project = stack
    add_images(images, project, tmp_path / "src", make_image, 20)
    result = embed(stack).result
    stored = read_map(images.projects.path_of(project), result["extractor_fp"], INSTANT)
    assert stored is not None and len(stored.ids) == 20 and stored.method == "pca"


def test_two_embeddings_asked_at_once_queue_one_job_and_another_threshold_queues_another(
    stack, tmp_path, make_image, at_once
):
    scheduler, images, components, devices, project = stack
    add_images(images, project, tmp_path / "src", make_image, 3)
    ask = partial(submit_embed, scheduler, images, components, devices, project, "fakenet", limits=FAST)
    with scheduler.hold():
        jobs = at_once(scheduler, ask)
        other = ask(threshold=0.5)
    assert len(jobs) == 2 and jobs[0].id == jobs[1].id and other.id != jobs[0].id
    assert [job.kind for job in scheduler.list(project)].count("ml_embed") == 2
    scheduler.wait(other.id, WAIT)


def test_a_component_that_does_not_group_leaves_the_groups_of_the_project(
    stack, tmp_path, make_image, component_kit
):
    scheduler, images, components, devices, project = stack
    add_images(images, project, tmp_path / "src", make_image, 4)
    grouped = embed(stack).result
    folder = component_kit.write(tmp_path / "loose", model="other")
    data = component_kit.data(None, "other")
    (folder / "fakenet.json").write_text(json.dumps({**data, "near_duplicates": False}), encoding="utf-8")
    loose = Components((folder,))
    assert loose.get("fakenet").near_duplicates is False and components.get("fakenet").near_duplicates
    job = submit_embed(scheduler, images, loose, devices, project, "fakenet", limits=FAST)
    done = scheduler.wait(job.id, WAIT)
    assert done.state == "done" and done.result["extractor_fp"] != grouped["extractor_fp"]
    assert done.result["groups"] == grouped["groups"]  # the groups of the first extractor, untouched
    assert load_groups(images.projects.path_of(project)).extractor_fp == grouped["extractor_fp"]


def test_a_component_that_does_not_group_reports_no_groups_when_there_are_none(
    stack, tmp_path, make_image, component_kit
):
    scheduler, images, _, devices, project = stack
    add_images(images, project, tmp_path / "src", make_image, 2)
    folder = component_kit.write(tmp_path / "loose")
    data = component_kit.data(None, "fake")
    (folder / "fakenet.json").write_text(json.dumps({**data, "near_duplicates": False}), encoding="utf-8")
    job = submit_embed(scheduler, images, Components((folder,)), devices, project, "fakenet", limits=FAST)
    done = scheduler.wait(job.id, WAIT)
    assert done.state == "done" and done.result["groups"] is None
    assert load_groups(images.projects.path_of(project)) is None


def test_a_copy_with_tiny_changes_lands_in_the_group_of_its_original(stack, tmp_path, make_image):
    scheduler, images, components, devices, project = stack
    original = make_image(tmp_path / "a" / "x.png", seed=7, size=(60, 40))
    pixels = np.array(Image.open(original))
    pixels[0, 0] = 255 - pixels[0, 0]  # one pixel changed: other bytes, another id
    Image.fromarray(pixels).save(tmp_path / "a" / "y.png")
    images.ingest(
        project,
        [Candidate(tmp_path / "a" / name, name, "a") for name in ("x.png", "y.png")],
        lambda *_: None,
        lambda: False,
    )
    done = embed(stack, threshold=0.99)
    by_image = load_groups(images.projects.path_of(project)).by_image
    assert done.result["groups"]["groups"] == 1 and len(set(by_image.values())) == 1


def test_a_cancel_keeps_the_segments_already_committed(stack, tmp_path, make_image, component_kit):
    scheduler, images, components, devices, project = stack
    slow = Components((component_kit.write(tmp_path / "slow", model="slow"),))
    count = 32  # far more batches than a slow runner can finish between the read and the cancel
    add_images(images, project, tmp_path / "src", make_image, count)
    job = submit_embed(scheduler, images, slow, devices, project, "fakenet", limits=FAST)
    while scheduler.get(job.id).done < 4:
        threading.Event().wait(0.02)
    scheduler.cancel(job.id)
    done = scheduler.wait(job.id, WAIT)
    assert done.state == "cancelled" and done.result["cancelled"] is True
    kept = EmbeddingStore(scheduler.workspace.root, done.result["extractor_fp"]).stats().vectors
    assert kept == done.result["embedded"] and 4 <= kept < count
    assert done.result["groups"]["images"] == kept
    again = submit_embed(scheduler, images, slow, devices, project, "fakenet", limits=FAST)
    finished = scheduler.wait(again.id, WAIT).result  # the same extractor: only the rest is embedded
    assert finished["missing"] == count - kept and finished["groups"]["images"] == count


def test_refusals_happen_before_queueing(stack, tmp_path, component_kit):
    scheduler, images, components, devices, project = stack
    with pytest.raises(ComponentNotFound):
        submit_embed(scheduler, images, components, devices, project, "nothing")
    with pytest.raises(DeviceUnavailable):
        submit_embed(scheduler, images, components, devices, project, "fakenet", device="cuda:7")
    weights = {
        "file": "m.bin",
        "repo": "o/n",
        "revision": "a" * 40,
        "sha256": "b" * 64,
        "bytes": 5,
        "licence": "X",
    }
    heavy = Components((component_kit.write(tmp_path / "heavy", weights),))
    with pytest.raises(WeightsConsentRequired):
        submit_embed(scheduler, images, heavy, devices, project, "fakenet")
    assert scheduler.list() == []


def test_the_spec_carries_the_component_and_the_batch_of_the_device(fake_components):
    extractor = choose_extractor(fake_components.get("fakenet"), None, "cpu", 112)
    spec = build_spec("j9", extractor, "cpu", None, [{"id": "a", "path": "p"}])
    assert spec["op"] == "embed" and spec["family"] == "fakenet"
    assert spec["component"]["size"] == 112 and spec["component"]["weights"] is None
    assert spec["component"]["token"] == "cls"  # the worker pools as the component file says
    assert spec["params"] == {"batch_size": 2, "segment_size": 8, "views": 1}
    assert spec["threads"] >= 1
    assert choose_extractor(fake_components.get("fakenet"), None, "cpu").fingerprint != extractor.fingerprint
    turned = choose_extractor(fake_components.get("fakenet"), None, "cpu", 112, views=8)
    assert build_spec("j9", turned, "cpu", None, [])["params"]["views"] == 8
    assert turned.fingerprint != extractor.fingerprint and turned.description["views"] == 8
    with pytest.raises(ValueError):
        choose_extractor(fake_components.get("fakenet"), None, "cpu", views=3)


def test_the_sink_refuses_segments_outside_the_run_folder_or_damaged(tmp_path):
    store = EmbeddingStore(tmp_path / "ws", "fp")
    sink = SegmentSink(store, tmp_path / "run")
    (tmp_path / "run").mkdir()
    sink(Message("log", "j", "t", {"message": "x"}))
    with pytest.raises(WorkerProtocol):
        sink(Message("segment", "j", "t", {"path": "../x.npy", "ids_path": "x.json", "count": 1}))
    np.save(tmp_path / "run" / "s.npy", np.ones((1, 3), dtype=np.float32))
    (tmp_path / "run" / "s.json").write_text('["a"]', encoding="utf-8")
    with pytest.raises(WorkerProtocol):
        sink(Message("segment", "j", "t", {"path": "s.npy", "ids_path": "s.json", "count": 1}))
    assert sink.committed == 0


def test_the_embed_job_leaves_excluded_images_out(stack, tmp_path, make_image):
    images, project = stack[1], stack[4]
    add_images(images, project, tmp_path / "src", make_image, 2)
    first = next(iter(images.load(project)))
    images.exclusions.exclude(project, [first])
    assert first not in [item["id"] for item in project_inputs(images, project)]
    assert len(project_inputs(images, project)) == 1
