import base64
import io
import json
import sys
from pathlib import Path

from PIL import Image

from continuous_learning.labeling.shapes.crossing import rings_cross
from continuous_learning.ml.catalog.components import COMPONENTS_DIR, Components
from continuous_learning.ml.core.bench import record
from continuous_learning.ml.envs.devices import Probe, core_cpu
from continuous_learning.ml.segmentation.sam_cache import SamCache
from continuous_learning.projects.image_records import Candidate

WAIT = 60


def write_catalogue(folder, name="sam21"):
    """The real component file (``sam21.json``) with one variant and no weights to download."""
    data = json.loads((COMPONENTS_DIR / f"{name}.json").read_text(encoding="utf-8"))
    data["worker"] = str((COMPONENTS_DIR / data["worker"]).resolve())
    data["variants"] = [{**data["variants"][0], "weights": None}]
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.json").write_text(json.dumps(data), encoding="utf-8")
    return Components((folder,))


def probe(client, monkeypatch, modules):
    answer = Probe(python=str(Path(sys.executable)), ok=True, devices=(core_cpu(),), modules=modules)
    monkeypatch.setattr(client.app.state.devices, "get", lambda refresh=False: answer)


def test_the_state_lists_the_variants_the_missing_modules_and_the_cache(client, monkeypatch):
    probe(client, monkeypatch, {"torch": True})
    root = client.app.state.projects.workspace.root
    cache = SamCache(root, "sam21", "tiny")
    cache.path_of("img").parent.mkdir(parents=True, exist_ok=True)
    cache.path_of("img").write_bytes(b"x" * 10)
    body = client.get("/api/ml/sam").json()
    assert body["component"] == "sam21" and body["licence"]["code"] == "Apache-2.0"
    assert body["installed"] is False and body["missing"] == ["sam2"]
    assert "install" not in body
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


def test_the_engines_list_both_networks_with_the_licence_of_their_weights(client):
    engines = client.get("/api/ml/sam/engines").json()["engines"]
    assert [item["component"] for item in engines] == ["sam21", "mobilesam", "samhq"]
    assert [item["family"] for item in engines] == ["int-sam21", "int-mobilesam", "int-samhq"]
    assert [item["licence"] for item in engines] == ["Apache-2.0", "MIT", "Apache-2.0"]
    assert [item["default"] for item in engines] == [True, False, False]
    assert not any(item["research_only"] for item in engines)
    assert [item["extra"] for item in engines] == ["sam", "mobilesam", "samhq"]
    assert all(isinstance(item["installed"], bool) for item in engines)


def test_the_fast_mode_state_and_every_route_refuse_a_component_that_is_not_a_click_network(
    client, monkeypatch
):
    probe(client, monkeypatch, {"torch": True})
    state = client.get("/api/ml/sam?component=mobilesam").json()
    assert state["component"] == "mobilesam" and state["missing"] == ["mobile_sam"]
    assert [item["id"] for item in state["variants"]] == ["vit_t"]
    assert client.get("/api/ml/sam?component=dinov2").json()["code"] == "invalid_request"
    project = client.post("/api/projects", json={"name": "P"}).json()["id"]
    body = {"image_ids": ["i0001"], "component": "dinov2"}
    assert (
        client.post(f"/api/projects/{project}/ml/sam/prepare", json=body).json()["code"] == "invalid_request"
    )
    body = {"image_ids": ["i0001"], "component": "mobilesam"}
    missing = client.post(f"/api/projects/{project}/ml/sam/prepare", json=body)
    assert (
        missing.json()["code"] == "component_not_installed"
        and missing.json()["params"]["extra"] == "mobilesam"
    )


def test_prepare_is_refused_before_queueing(client, monkeypatch):
    probe(client, monkeypatch, {"torch": True})
    project = client.post("/api/projects", json={"name": "P"}).json()["id"]
    body = {"image_ids": ["i0001"]}
    assert client.post("/api/projects/p9999/ml/sam/prepare", json=body).status_code == 404
    missing = client.post(f"/api/projects/{project}/ml/sam/prepare", json=body)
    assert missing.status_code == 409 and missing.json()["code"] == "component_not_installed"
    assert missing.json()["params"]["extra"] == "sam"


def test_prepare_asks_for_the_consent_before_a_download(client, monkeypatch):
    probe(client, monkeypatch, {"torch": True, "sam2": True})
    project = client.post("/api/projects", json={"name": "P"}).json()["id"]
    refused = client.post(f"/api/projects/{project}/ml/sam/prepare", json={"image_ids": ["i0001"]})
    assert refused.status_code == 409 and refused.json()["code"] == "weights_consent_required"
    assert refused.json()["params"]["licence"] == "Apache-2.0" and refused.json()["params"]["mb"] == 156


def ready_app(client, monkeypatch, tmp_path, make_image, count=2):
    """A project with images, a catalogue without weights to download and the fake network."""
    probe(client, monkeypatch, {"torch": True, "sam2": True})
    client.app.state.components = write_catalogue(tmp_path / "catalogue")
    client.app.state.sam_helpers.test = {"fake": True}
    project = client.post("/api/projects", json={"name": "P"}).json()["id"]
    paths = [make_image(tmp_path / "src" / f"{n}.jpg", seed=n, size=(60, 40)) for n in range(count)]
    images = client.app.state.images
    images.ingest(
        project,
        [Candidate(path, path.name, str(path.parent)) for path in paths],
        lambda *_: None,
        lambda: False,
    )
    return project, list(images.load(project))


def prepare(client, project, image_ids):
    return client.post(f"/api/projects/{project}/ml/sam/prepare", json={"image_ids": image_ids})


def test_prepare_queues_the_missing_images_once_and_then_they_are_ready(
    client, monkeypatch, tmp_path, make_image
):
    project, (first, second) = ready_app(client, monkeypatch, tmp_path, make_image)
    assert prepare(client, "p9999", [first]).status_code == 404
    assert prepare(client, project, []).status_code == 422
    answer = prepare(client, project, [first]).json()
    assert (
        answer["ready"] == {first: False} and answer["variant"] == "tiny" and answer["encode_seconds"] is None
    )
    job = answer["job"]["id"]
    again = prepare(client, project, [first]).json()
    assert again["job"] is None or again["job"]["id"] == job  # followed, never queued twice
    assert client.app.state.scheduler.wait(job, WAIT).state == "done"
    assert any(key[-1] == "decoder" for key in client.app.state.sam_helpers.helpers)  # warmed for the clicks
    done = prepare(client, project, [first]).json()
    assert done == {**done, "ready": {first: True}, "job": None}
    other = prepare(client, project, [first, second]).json()
    assert other["ready"] == {first: True, second: False} and other["job"]["id"] != job
    client.app.state.scheduler.wait(other["job"]["id"], WAIT)
    record(client.app.state.workspace.root, "int-sam21:tiny:cpu", {"encode_seconds": 1.5})
    assert prepare(client, project, [second]).json()["encode_seconds"] == 1.5
    client.post("/api/ml/sam/close")


def test_decode_turns_clicks_into_candidates_without_saving_anything(
    client, monkeypatch, tmp_path, make_image
):
    project, (first, second) = ready_app(client, monkeypatch, tmp_path, make_image)
    url = f"/api/projects/{project}/ml/sam/decode"
    assert client.post(url, json={"image_id": "nope", "points": [[0.5, 0.5, 1]]}).status_code == 404
    for wrong in ({"points": []}, {"points": [[0.5, 0.5, 2]]}, {"points": [[1.5, 0.5, 1]]}):
        assert client.post(url, json={"image_id": first, **wrong}).json()["code"] == "invalid_request"
    early = client.post(url, json={"image_id": first, "points": [[0.5, 0.5, 1]]})
    assert early.status_code == 409 and early.json()["code"] == "sam_not_prepared"
    client.app.state.scheduler.wait(prepare(client, project, [first]).json()["job"]["id"], WAIT)
    try:
        three = client.post(url, json={"image_id": first, "points": [[0.25, 0.5, 1]]}).json()
        assert len(three["candidates"]) == 3 and three["best"] is not None
        areas = [item["area"] for item in three["candidates"]]
        assert areas == sorted(areas)
        png = base64.b64decode(three["candidates"][0]["png"])
        assert Image.open(io.BytesIO(png)).size == (60, 40)
        boxed = client.post(
            url,
            json={"image_id": first, "points": [[0.2, 0.5, 1], [0.8, 0.5, 0]], "box": [0.9, 0.9, 0.1, 0.1]},
        ).json()
        assert len(boxed["candidates"]) == 1
    finally:
        assert client.post("/api/ml/sam/close").json() == {"stopped": 2}  # the encoder and the decoder
    assert client.post("/api/ml/sam/close").json() == {"stopped": 0}


def mask_png(boxes, holes=()):
    """The base64 PNG of a 60 x 40 mask: the (left, top, right, bottom) boxes set, then the holes cleared."""
    pixels = Image.new("L", (60, 40), 0)
    for box in boxes:
        pixels.paste(255, box)
    for box in holes:
        pixels.paste(0, box)
    buffer = io.BytesIO()
    pixels.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def test_outline_traces_a_candidate_into_polygons_without_saving_anything(
    client, monkeypatch, tmp_path, make_image
):
    project, (first, _) = ready_app(client, monkeypatch, tmp_path, make_image)
    url = f"/api/projects/{project}/ml/sam/outline"
    assert client.post(url, json={"image_id": "nope", "png": mask_png([])}).status_code == 404
    assert (
        client.post(url, json={"image_id": first, "png": "not base64!"}).json()["code"] == "invalid_request"
    )
    assert client.post(url, json={"image_id": first, "png": mask_png([])}).json() == {"polygons": []}
    two = client.post(url, json={"image_id": first, "png": mask_png([(6, 5, 30, 15), (36, 25, 54, 35)])})
    polygons = two.json()["polygons"]
    assert len(polygons) == 2 and all(len(item["points"]) == 4 and item["holes"] == [] for item in polygons)
    corners = {tuple(point) for item in polygons for point in item["points"]}
    assert (6 / 60, 5 / 40) in corners and (54 / 60, 35 / 40) in corners  # relative to the image
    ring = mask_png([(6, 5, 54, 35)], holes=[(20, 15, 30, 25)])
    holed = client.post(url, json={"image_id": first, "png": ring}).json()["polygons"]
    assert len(holed) == 1 and len(holed[0]["holes"]) == 1 and len(holed[0]["holes"][0]) == 4
    assert holed[0]["outline"] == [holed[0]["points"], *holed[0]["holes"]] and holed[0]["tolerance"] == 1.0


def test_outline_cuts_off_a_corner_the_outline_passes_twice_and_keeps_the_traced_outline(
    client, monkeypatch, tmp_path, make_image
):
    project, (first, _) = ready_app(client, monkeypatch, tmp_path, make_image)
    holes = [(10, 10, 15, 15), (15, 15, 30, 35)]  # the first hole meets the outside by a corner
    pinched = mask_png([(6, 5, 30, 35)], holes=holes)
    (polygon,) = client.post(
        f"/api/projects/{project}/ml/sam/outline", json={"image_id": first, "png": pinched}
    ).json()["polygons"]
    assert not rings_cross([polygon["points"], *polygon["holes"]])
    assert not rings_cross(polygon["outline"])
    cut = [round(15.25 / 60, 6), 15 / 40]  # a quarter of a pixel from the shared corner
    assert cut in polygon["outline"][0]


def test_outline_leaves_out_the_specks_of_a_candidate(client, monkeypatch, tmp_path, make_image):
    project, (first, _) = ready_app(client, monkeypatch, tmp_path, make_image)
    png = mask_png([(6, 5, 30, 15), (36, 25, 54, 35), (58, 38, 59, 39)])  # the last is one pixel
    polygons = client.post(
        f"/api/projects/{project}/ml/sam/outline", json={"image_id": first, "png": png}
    ).json()["polygons"]
    assert len(polygons) == 2
    assert all(max(point[0] for point in item["points"]) < 58 / 60 for item in polygons)


def test_the_fine_edges_network_has_its_own_cache(client, monkeypatch, tmp_path, make_image):
    project, (first, _) = ready_app(client, monkeypatch, tmp_path, make_image)
    probe(client, monkeypatch, {"torch": True, "segment_anything_hq": True})
    client.app.state.components = write_catalogue(tmp_path / "hq", "samhq")
    answer = client.post(
        f"/api/projects/{project}/ml/sam/prepare", json={"image_ids": [first], "component": "samhq"}
    ).json()
    assert answer["variant"] == "tiny" and answer["ready"] == {first: False}
    assert client.app.state.scheduler.wait(answer["job"]["id"], WAIT).state == "done"
    root = client.app.state.workspace.root
    assert SamCache(root, "samhq", "tiny").has(first) and not SamCache(root, "sam21", "tiny").has(first)
    try:
        body = {"image_id": first, "points": [[0.25, 0.5, 1]], "component": "samhq"}
        found = client.post(f"/api/projects/{project}/ml/sam/decode", json=body).json()
        assert found["candidates"]  # the fake network gives three; the HQ decoder one
    finally:
        client.post("/api/ml/sam/close")


def test_prepare_refuses_an_image_the_project_does_not_have_and_queues_nothing(
    client, monkeypatch, tmp_path, make_image
):
    project, (first, _) = ready_app(client, monkeypatch, tmp_path, make_image)
    jobs = client.app.state.scheduler
    for wrong in ("i9999", "../x"):
        answer = prepare(client, project, [first, wrong])
        assert answer.status_code == 404 and answer.json()["code"] == "image_not_found"
    assert jobs.list(project) == []
