import json
import sys
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from continuous_learning.core.errors_install import WeightsChecksumMismatch
from continuous_learning.core.errors_ml import ComponentNotInstalled, WeightsConsentRequired
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.media.images import Images
from continuous_learning.ml.catalog.components import COMPONENTS_DIR, Components
from continuous_learning.ml.catalog.weights import ensure_weights, is_cached
from continuous_learning.ml.core.runner import Limits
from continuous_learning.ml.envs.devices import DeviceProbe, best_device
from continuous_learning.ml.segmentation.sam import (
    TWIN_KEYS,
    build_spec,
    choose,
    covers,
    encode_params,
    submit_encode,
)
from continuous_learning.ml.segmentation.sam_cache import SamCache
from continuous_learning.ml.segmentation.sam_helper import SamHelpers
from continuous_learning.projects.image_records import Candidate
from continuous_learning.projects.projects import Projects

WAIT = 60
FAST = Limits(heartbeat=20.0, cancel_grace=5.0, exit_grace=5.0, poll=0.02)
REVISION = "b" * 40
FAKE = {"fake": True}


def write_catalogue(folder, weights=None, requires=()):
    """The real ``sam21.json`` with one variant, the given weights and no required module."""
    data = json.loads((COMPONENTS_DIR / "sam21.json").read_text(encoding="utf-8"))
    data["requires"] = list(requires)
    data["worker"] = str((COMPONENTS_DIR / data["worker"]).resolve())
    data["variants"] = [{**data["variants"][0], "weights": weights}]
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "sam21.json").write_text(json.dumps(data), encoding="utf-8")
    return Components((folder,))


@pytest.fixture
def stack(tmp_path):
    with Workspace.open(tmp_path / "ws") as workspace:
        projects = Projects(workspace)
        images = Images(projects)
        scheduler = Scheduler(workspace)
        scheduler.start()
        devices = DeviceProbe(Path(sys.executable), [])
        yield scheduler, images, write_catalogue(tmp_path / "c"), devices, projects.create("Tiles").id
        scheduler.shutdown()


def add_images(images, project, folder, make_image, count, start=0):
    paths = [make_image(folder / f"{n}.jpg", seed=n, size=(60, 40)) for n in range(start, start + count)]
    candidates = [Candidate(path, path.name, str(folder)) for path in paths]
    images.ingest(project, candidates, lambda *_: None, lambda: False)


def encode(stack, **options):
    scheduler, images, components, devices, project = stack
    job = submit_encode(
        scheduler, images, components, devices, project, "sam21", limits=FAST, test=FAKE, **options
    )
    return scheduler.wait(job.id, WAIT)


def test_the_job_encodes_only_what_is_not_cached_and_a_second_run_is_all_hits(stack, tmp_path, make_image):
    scheduler, images, _, devices, project = stack
    add_images(images, project, tmp_path / "src", make_image, 3)
    done = encode(stack)
    assert done.state == "done", (done.error_code, done.error_params)
    assert (done.kind, done.lane) == ("ml_sam_encode", best_device(devices.get()))
    result = done.result
    assert (result["images"], result["hits"], result["missing"], result["encoded"]) == (3, 0, 3, 3)
    cache = SamCache(scheduler.workspace.root, "sam21", "tiny")
    assert cache.stats().files == 3 and not list(cache.folder.glob("*.part"))
    again = encode(stack).result
    assert (again["hits"], again["missing"], again["encoded"]) == (3, 0, 0)
    add_images(images, project, tmp_path / "src", make_image, 1, start=3)
    more = encode(stack).result
    assert (more["hits"], more["missing"], more["encoded"]) == (3, 1, 1)
    arrays = np.load(cache.path_of(next(iter(images.load(project)))))
    assert arrays["image_embed"].dtype == np.float16


def test_jobs_with_the_warm_encoder_load_the_network_once(stack, tmp_path, make_image):
    scheduler, images, _, _, project = stack
    add_images(images, project, tmp_path / "src", make_image, 3)
    first, second, third = list(images.load(project))
    helpers = SamHelpers(scheduler.workspace.root, test=FAKE)
    try:
        one = encode(stack, image_ids=[first, second], warm=helpers)
        worker = next(iter(helpers.helpers.values()))
        two = encode(stack, image_ids=[third], warm=helpers)
        assert (one.state, one.result["encoded"], two.state, two.result["encoded"]) == ("done", 2, "done", 1)
        assert one.result["load_seconds"] > 0 and two.result["load_seconds"] == 0
        assert next(iter(helpers.helpers.values())) is worker and worker.alive()
        cache = SamCache(scheduler.workspace.root, "sam21", "tiny")
        assert cache.missing([first, second, third]) == []
    finally:
        helpers.shutdown()


def test_a_job_can_encode_only_some_images_in_the_order_given(stack, tmp_path, make_image):
    scheduler, images, _, _, project = stack
    add_images(images, project, tmp_path / "src", make_image, 3)
    first, second, third = list(images.load(project))
    done = encode(stack, image_ids=[third, "unknown", first, third])
    assert done.params["images"] == f"{third},unknown,{first}"
    assert (done.result["images"], done.result["encoded"]) == (2, 2)
    cache = SamCache(scheduler.workspace.root, "sam21", "tiny")
    assert cache.missing([first, second, third]) == [second]


def test_a_precision_is_its_own_cache_and_a_ceiling_evicts(stack, tmp_path, make_image):
    scheduler, images, _, _, project = stack
    add_images(images, project, tmp_path / "src", make_image, 2)
    assert encode(stack, precision="f32").result["precision"] == "f32"
    assert encode(stack).result["hits"] == 0  # the half precision files are not the single precision ones
    small = encode(stack, precision="f32", ceiling=1).result
    assert small["hits"] == 2 and small["evicted"] == 2  # the half precision ones go, the job's own stay
    root = scheduler.workspace.root
    ids = list(images.load(project))
    assert SamCache(root, "sam21", "tiny", "f32").missing(ids) == []
    assert SamCache(root, "sam21", "tiny").missing(ids) == ids


def test_the_params_of_an_encoding_name_its_network_and_the_images_asked_for_once(tmp_path):
    chosen = choose(write_catalogue(tmp_path / "c").get("sam21"), None, "cpu")
    every = encode_params(tmp_path, chosen, "cpu", None)
    assert {key: every[key] for key in TWIN_KEYS} == {
        "component": "sam21",
        "variant": chosen.variant.id,
        "device": "cpu",
        "precision": chosen.precision,
    }
    assert "images" not in every
    assert encode_params(tmp_path, chosen, "cpu", ["b", "a", "b"])["images"] == "b,a"


def test_an_encoding_covers_every_image_without_a_list_or_the_images_it_lists():
    assert covers(["a"], SimpleNamespace(params={}))
    assert covers(None, SimpleNamespace(params={}))
    assert covers(["a", "b"], SimpleNamespace(params={"images": "a,b,c"}))
    assert not covers(["a", "d"], SimpleNamespace(params={"images": "a,b,c"}))
    assert not covers(None, SimpleNamespace(params={"images": "a,b,c"}))


def test_two_encodings_asked_at_once_queue_one_job_and_a_covered_request_follows_it(
    stack, tmp_path, make_image, at_once
):
    scheduler, images, components, devices, project = stack
    add_images(images, project, tmp_path / "src", make_image, 3)
    first, second, third = images.load(project)
    ask = partial(submit_encode, scheduler, images, components, devices, project, "sam21", test=FAKE)
    with scheduler.hold():
        jobs = at_once(scheduler, partial(ask, image_ids=[first, second]))
        assert len(jobs) == 2 and jobs[0].id == jobs[1].id
        assert ask(image_ids=[second]).id == jobs[0].id  # the images are part of the job already queued
        other = ask(image_ids=[third])
        assert other.id != jobs[0].id
    for job in (jobs[0], other):
        scheduler.wait(job.id, WAIT)


def test_a_download_is_refused_before_queueing_without_consent(tmp_path, stack):
    scheduler, images, _, devices, project = stack
    weights = {
        "file": "model.pt",
        "repo": "org/net",
        "revision": REVISION,
        "sha256": "c" * 64,
        "bytes": 123_000_000,
        "licence": "Apache-2.0",
    }
    components = write_catalogue(tmp_path / "w", weights)
    with pytest.raises(WeightsConsentRequired) as raised:
        submit_encode(scheduler, images, components, devices, project, "sam21", test=FAKE)
    assert raised.value.params["mb"] == 123 and raised.value.params["licence"] == "Apache-2.0"
    assert not is_cached(
        scheduler.workspace.root, components.get("sam21"), components.get("sam21").variant("tiny")
    )


def test_a_missing_package_names_the_sam_extra(stack):
    scheduler, images, _, devices, project = stack
    needing = Components()
    with pytest.raises(ComponentNotInstalled) as raised:
        submit_encode(scheduler, images, needing, devices, project, "sam21")
    assert raised.value.params["extra"] == "sam" and "sam2" in raised.value.params["missing"]


def test_the_choice_checks_the_kind_the_variant_and_the_precision():
    component = Components().get("sam21")
    assert choose(component, None, "cpu").variant.id == "tiny"
    assert choose(component, None, "cuda:0").variant.id == "small"
    assert choose(component, "large", "cpu", "f32").precision == "f32"
    with pytest.raises(ValueError):
        choose(component, None, "cpu", "f8")
    other = Components().get("dinov2")
    with pytest.raises(ValueError):
        choose(other, None, "cpu")


def test_the_spec_carries_the_config_the_weights_and_the_test_knobs():
    component = Components().get("sam21")
    choice = choose(component, "tiny", "cpu")
    spec = build_spec("j1", choice, "cpu", Path("w.pt"), [{"id": "a", "path": "p", "out": "o"}], FAKE)
    assert spec["op"] == "encode" and spec["params"] == {"precision": "f16"} and spec["test"] == FAKE
    assert (
        spec["component"]["model"].endswith("sam2.1_hiera_t.yaml") and spec["component"]["weights"] == "w.pt"
    )
    assert "test" not in build_spec("j1", choice, "cuda:0", None, [])


class Quiet(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def test_a_sha256_mismatch_aborts_and_deletes_the_file(tmp_path):
    folder = tmp_path / "hub" / "org" / "net" / "resolve" / REVISION
    folder.mkdir(parents=True)
    payload = b"not the real weights" * 1000
    (folder / "model.pt").write_bytes(payload)
    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(Quiet, directory=str(tmp_path / "hub")))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        weights = {
            "file": "model.pt",
            "repo": "org/net",
            "revision": REVISION,
            "sha256": "d" * 64,
            "bytes": len(payload),
            "licence": "Apache-2.0",
        }
        component = write_catalogue(tmp_path / "c", weights).get("sam21")
        variant = component.variant("tiny")
        hub = f"http://127.0.0.1:{server.server_address[1]}"
        with pytest.raises(WeightsChecksumMismatch):
            ensure_weights(tmp_path / "ws", component, variant, True, lambda *_: None, lambda: False, hub)
    finally:
        server.shutdown()
        server.server_close()
    assert not is_cached(tmp_path / "ws", component, variant)
    assert not list((tmp_path / "ws" / "cache" / "weights").glob("*"))
