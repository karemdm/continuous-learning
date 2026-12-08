import hashlib
import io
import os
import threading

import pytest
from PIL import Image

from continuous_learning.data.media import image_ingest as images_module
from continuous_learning.ml.models import reserve_number, write_card
from continuous_learning.ml.versions import write_order

WAIT = 10


def create(client, name="Flowers"):
    response = client.post("/api/projects", json={"name": name})
    assert response.status_code == 201, response.text
    return response.json()["id"]


@pytest.fixture
def pid(client):
    return create(client)


@pytest.fixture
def folder(tmp_path, make_image):
    root = tmp_path / "photos"
    for number in range(4):
        make_image(root / f"{number}.jpg", seed=number, size=(120, 80))
    return root


def import_folder(client, pid, path, **headers):
    return client.post(f"/api/projects/{pid}/images/import-folder", json={"path": str(path)}, headers=headers)


def wait_for(client, job_id):
    """Wait for a job through the scheduler (no polling) and read it through the API."""
    client.app.state.scheduler.wait(job_id, WAIT)
    return client.get(f"/api/jobs/{job_id}").json()


def import_done(client, pid, path):
    response = import_folder(client, pid, path)
    assert response.status_code == 202, response.text
    return wait_for(client, response.json()["id"])


def test_import_folder_queues_a_job_whose_result_has_the_counts(client, pid, folder):
    (folder / "copy.jpg").write_bytes((folder / "0.jpg").read_bytes())
    (folder / "broken.png").write_bytes(b"not an image")
    (folder / "readme.txt").write_text("x", encoding="utf-8")
    response = import_folder(client, pid, folder)
    assert response.status_code == 202
    queued = response.json()
    assert queued["kind"] == "import_images" and queued["project"] == pid
    assert queued["state"] in ("queued", "running", "done")
    job = wait_for(client, queued["id"])
    assert job["state"] == "done" and job["progress"] == {"done": 6, "total": 6, "unit": "items"}
    result = job["result"]
    assert result["refused"] == [{"name": "broken.png", "code": "not_an_image", "params": {}}]
    assert result["counts"] == {
        "added": 4,
        "duplicates": 1,
        "refused": 1,
        "ignored": 1,
        "total": 6,
        "masks": 0,
        "masks_unsure": 0,
    }
    assert result["cancelled"] is False
    listed = client.get(f"/api/projects/{pid}/images").json()["items"]
    assert [item["name"] for item in listed] == ["0.jpg", "1.jpg", "2.jpg", "3.jpg"]
    assert listed[0]["aliases"] == ["copy.jpg"]


def test_importing_again_adds_nothing(client, pid, folder):
    import_done(client, pid, folder)
    body = import_done(client, pid, folder)["result"]
    assert body["counts"] == {
        "added": 0,
        "duplicates": 4,
        "refused": 0,
        "ignored": 0,
        "total": 4,
        "masks": 0,
        "masks_unsure": 0,
    }
    assert client.get(f"/api/projects/{pid}/images").json()["total"] == 4


@pytest.mark.parametrize(
    ("kind", "status", "code"),
    [("missing", 422, "folder_not_found"), ("file", 422, "folder_not_found")],
)
def test_folder_is_validated(client, pid, tmp_path, kind, status, code):
    target = tmp_path / "nowhere"
    if kind == "file":
        target = tmp_path / "file.txt"
        target.write_text("x", encoding="utf-8")
    response = import_folder(client, pid, target)
    assert (response.status_code, response.json()["code"]) == (status, code)
    assert response.json()["params"] == {}  # the path goes to the log only


def test_unreadable_folder_is_reported(client, pid, folder, monkeypatch):
    def deny(path):
        raise PermissionError

    monkeypatch.setattr(os, "scandir", deny)
    response = import_folder(client, pid, folder)
    assert (response.status_code, response.json()["code"]) == (422, "folder_not_readable")


def test_import_into_a_missing_project_is_404(client, folder):
    response = import_folder(client, "p0042", folder)
    assert (response.status_code, response.json()["code"]) == (404, "project_not_found")


@pytest.mark.parametrize("body", [{}, {"path": ""}, {"path": "x", "extra": 1}, {"path": 5}])
def test_import_body_is_validated(client, pid, body):
    response = client.post(f"/api/projects/{pid}/images/import-folder", json=body)
    assert (response.status_code, response.json()["code"]) == (422, "invalid_request")


def test_upload_accepts_several_files(client, pid, tmp_path, make_image):
    one = make_image(tmp_path / "one.png", seed=1).read_bytes()
    two = make_image(tmp_path / "two.webp", seed=2).read_bytes()
    response = client.post(
        f"/api/projects/{pid}/images/upload",
        files=[
            ("files", ("one.png", one, "image/png")),
            ("files", ("sub/two.webp", two, "image/webp")),
            ("files", ("again.png", one, "image/png")),
            ("files", ("bad.jpg", b"nope", "image/jpeg")),
        ],
    )
    assert response.status_code == 202, response.text
    queued = response.json()
    assert queued["params"] == {"source": "upload", "files": 4, "detect_masks": True}
    result = wait_for(client, queued["id"])["result"]
    assert result["counts"] == {
        "added": 2,
        "duplicates": 1,
        "refused": 1,
        "ignored": 0,
        "total": 4,
        "masks": 0,
        "masks_unsure": 0,
    }
    assert result["refused"] == [{"name": "bad.jpg", "code": "not_an_image", "params": {}}]
    listed = client.get(f"/api/projects/{pid}/images").json()["items"]
    assert listed[0]["aliases"] == ["again.png"] and listed[0]["group"].startswith("upload-")


def test_upload_without_files_is_invalid(client, pid):
    response = client.post(f"/api/projects/{pid}/images/upload", data={"other": "x"})
    assert (response.status_code, response.json()["code"]) == (422, "invalid_request")


def test_upload_into_a_missing_project_is_404(client, tmp_path, make_image):
    data = make_image(tmp_path / "a.png").read_bytes()
    response = client.post(
        "/api/projects/p0042/images/upload", files=[("files", ("a.png", data, "image/png"))]
    )
    assert response.status_code == 404


def test_list_is_paginated_in_import_order(client, pid, folder):
    import_done(client, pid, folder)
    first = client.get(f"/api/projects/{pid}/images", params={"offset": 0, "limit": 3}).json()
    last = client.get(f"/api/projects/{pid}/images", params={"offset": 3, "limit": 3}).json()
    assert (first["total"], first["offset"], first["limit"]) == (4, 0, 3)
    assert [item["name"] for item in first["items"]] == ["0.jpg", "1.jpg", "2.jpg"]
    assert [item["name"] for item in last["items"]] == ["3.jpg"]
    item = first["items"][0]
    assert set(item) == {
        "id",
        "name",
        "aliases",
        "width",
        "height",
        "bytes",
        "added",
        "group",
        "task",
        "boxes",
        "masks",
        "complete",
        "absent",
        "label",
        "reference",
        "suggestion",
        "reason",
    }
    assert (item["width"], item["height"]) == (120, 80)


def test_list_defaults_and_state_filter(client, pid, folder):
    import_done(client, pid, folder)
    body = client.get(f"/api/projects/{pid}/images", params={"state": "unlabeled"}).json()
    assert (body["total"], body["offset"], body["limit"], len(body["items"])) == (4, 0, 200, 4)


def test_list_filters_by_part_of_the_file_name(client, pid, folder):
    import_done(client, pid, folder)
    url = f"/api/projects/{pid}/images"
    body = client.get(url, params={"q": "2.JPG"}).json()
    assert body["total"] == 1 and [item["name"] for item in body["items"]] == ["2.jpg"]
    assert client.get(url, params={"q": "jpg", "limit": 2}).json()["total"] == 4
    assert client.get(url, params={"q": "   "}).json()["total"] == 4  # blank is no filter
    assert client.get(url, params={"q": "nothing"}).json()["total"] == 0
    assert (
        client.get(url, params={"q": "2", "state": "labeled"}).json()["total"] == 0
    )  # composes with the state


@pytest.mark.parametrize(
    ("params", "field"),
    [
        ({"q": "x" * 201}, "q"),
        ({"offset": -1}, "offset"),
        ({"limit": 0}, "limit"),
        ({"limit": 501}, "limit"),
        ({"limit": "many"}, "limit"),
        ({"state": "done"}, "state"),
    ],
)
def test_list_query_is_validated(client, pid, params, field):
    response = client.get(f"/api/projects/{pid}/images", params=params)
    assert response.status_code == 422
    assert response.json()["code"] == "invalid_request" and response.json()["params"] == {"fields": field}


def test_list_of_a_missing_project_is_404(client):
    assert client.get("/api/projects/p0042/images").status_code == 404


def first_id(client, pid):
    return client.get(f"/api/projects/{pid}/images").json()["items"][0]["id"]


def test_thumb_is_webp_with_cache_headers(client, pid, folder):
    import_done(client, pid, folder)
    image_id = first_id(client, pid)
    response = client.get(f"/api/images/{image_id}/thumb")
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/webp"
    assert response.headers["cache-control"] == "public, max-age=31536000, immutable"
    assert response.headers["etag"] == f'"{image_id}-256"'
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.content[:4] == b"RIFF"


def test_file_is_the_original_with_its_real_content_type(client, pid, folder, tmp_path, make_image):
    make_image(folder / "pic.png", seed=9)
    (folder / "pic.png").rename(folder / "disguised.jpg")  # the bytes are a PNG
    import_done(client, pid, folder)
    items = client.get(f"/api/projects/{pid}/images").json()["items"]
    for item in items:
        response = client.get(f"/api/images/{item['id']}/file")
        assert response.status_code == 200
        assert hashlib.sha256(response.content).hexdigest().startswith(item["id"])
        expected = "image/png" if item["name"] == "disguised.jpg" else "image/jpeg"
        assert response.headers["content-type"] == expected
        assert response.headers["etag"] == f'"{item["id"]}"'
        assert "immutable" in response.headers["cache-control"]


@pytest.mark.parametrize("route", ["thumb", "file"])
def test_conditional_request_gets_304(client, pid, folder, route):
    import_done(client, pid, folder)
    image_id = first_id(client, pid)
    etag = client.get(f"/api/images/{image_id}/{route}").headers["etag"]
    for header in (etag, f"W/{etag}", f'"other", {etag}', "*"):
        response = client.get(f"/api/images/{image_id}/{route}", headers={"If-None-Match": header})
        assert response.status_code == 304 and response.content == b""
        assert response.headers["etag"] == etag
    other = client.get(f"/api/images/{image_id}/{route}", headers={"If-None-Match": '"stale"'})
    assert other.status_code == 200


@pytest.mark.parametrize("route", ["thumb", "file"])
@pytest.mark.parametrize("image_id", ["0123456789abcdef", "nothex", "..%2F..%2Fworkspace.json", "A" * 16])
def test_unknown_ids_are_404(client, pid, folder, route, image_id):
    import_done(client, pid, folder)
    response = client.get(f"/api/images/{image_id}/{route}")
    assert response.status_code == 404
    assert response.json()["code"] in {"image_not_found", "not_found"}


def test_thumb_is_made_again_when_the_cache_was_cleared(client, pid, folder, settings):
    import_done(client, pid, folder)
    image_id = first_id(client, pid)
    for thumb in (settings.workspace / "cache" / "thumbs").rglob("*.webp"):
        thumb.unlink()
    assert client.get(f"/api/images/{image_id}/thumb").status_code == 200


def test_remove_deletes_from_the_index_and_stops_serving(client, pid, folder):
    import_done(client, pid, folder)
    ids = [item["id"] for item in client.get(f"/api/projects/{pid}/images").json()["items"]]
    response = client.request(
        "DELETE", f"/api/projects/{pid}/images", json={"ids": [ids[0], ids[1], "0" * 16]}
    )
    assert response.status_code == 200 and response.json() == {"removed": ids[:2]}
    assert client.get(f"/api/projects/{pid}/images").json()["total"] == 2
    assert client.get(f"/api/images/{ids[0]}/file").status_code == 404
    assert client.get(f"/api/images/{ids[3]}/file").status_code == 200


def test_file_stays_served_while_another_project_uses_it(client, pid, folder):
    other = create(client, "Other")
    import_done(client, pid, folder)
    import_done(client, other, folder)
    image_id = first_id(client, pid)
    client.request("DELETE", f"/api/projects/{pid}/images", json={"ids": [image_id]})
    assert client.get(f"/api/images/{image_id}/file").status_code == 200


@pytest.mark.parametrize("body", [{}, {"ids": "x"}, {"ids": [1]}, {"ids": [], "x": 1}])
def test_remove_body_is_validated(client, pid, body):
    response = client.request("DELETE", f"/api/projects/{pid}/images", json=body)
    assert (response.status_code, response.json()["code"]) == (422, "invalid_request")


def test_remove_from_a_missing_project_is_404(client):
    response = client.request("DELETE", "/api/projects/p0042/images", json={"ids": []})
    assert response.status_code == 404


def test_project_is_busy_while_the_import_runs(client, pid, folder, monkeypatch):
    seen = {}
    real = images_module.read_image

    def spy(path, thumb=None):
        if "delete" not in seen:  # the job runs in a worker thread; the server answers meanwhile
            seen["delete"] = client.delete(f"/api/projects/{pid}")
            seen["second"] = import_folder(client, pid, folder)  # one import at a time: refused
            seen["remove"] = client.request("DELETE", f"/api/projects/{pid}/images", json={"ids": []})
        return real(path, thumb)

    monkeypatch.setattr(images_module, "read_image", spy)
    first = import_folder(client, pid, folder)
    assert first.status_code == 202
    assert wait_for(client, first.json()["id"])["state"] == "done"
    for key in ("delete", "remove"):
        assert seen[key].status_code == 409 and seen[key].json()["code"] == "project_busy", key
    assert "import" in seen["delete"].json()["params"]["reason"]
    assert seen["second"].status_code == 409 and seen["second"].json()["code"] == "import_in_progress"
    assert pid not in seen["second"].json()["detail"] and "Flowers" in seen["second"].json()["detail"]
    again = import_folder(client, pid, folder)  # the first one is over: a new one is accepted
    assert again.status_code == 202
    second = wait_for(client, again.json()["id"])
    assert second["state"] == "done" and second["result"]["counts"]["duplicates"] == 4
    assert client.delete(f"/api/projects/{pid}").status_code == 204  # free again


def test_error_messages_follow_accept_language(client, pid, tmp_path):
    response = import_folder(client, pid, tmp_path / "nowhere", **{"Accept-Language": "pt-BR"})
    assert "não existe" in response.json()["detail"]


def test_openapi_lists_the_image_routes(client):
    paths = client.get("/api/openapi.json").json()["paths"]
    assert "/api/projects/{project_id}/images/import-folder" in paths
    assert "/api/images/{image_id}/thumb" in paths


def write_mask(path, size=(120, 80)):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("L", size, 0).save(path)
    return path


def test_import_folder_keeps_masks_by_default_and_reports_them(client, pid, folder):
    write_mask(folder / "0.png")
    job = import_done(client, pid, folder)
    assert job["params"]["detect_masks"] == 1
    assert job["result"]["counts"]["masks"] == 1 and job["result"]["counts"]["added"] == 4
    assert client.get(f"/api/projects/{pid}/images").json()["total"] == 4


def test_the_defect_region_of_an_image_is_its_mask_drawn_in_the_defect_colour(client, tmp_path, make_image):
    anomaly = client.post("/api/projects", json={"name": "Tiles", "types": ["anomaly"]}).json()["id"]
    root = tmp_path / "tiles"
    make_image(root / "0.jpg", seed=0, size=(120, 80))
    make_image(root / "1.jpg", seed=1, size=(120, 80))
    mask = Image.new("L", (120, 80), 0)
    mask.paste(255, (10, 20, 40, 50))
    mask.save(root / "0.png")
    import_done(client, anomaly, root)
    items = {item["name"]: item for item in client.get(f"/api/projects/{anomaly}/images").json()["items"]}
    assert (items["0.jpg"]["masks"], items["1.jpg"]["masks"]) == (1, 0)
    url = f"/api/projects/{anomaly}/images/{items['0.jpg']['id']}/defect-region.png"
    response = client.get(url)
    assert response.status_code == 200 and response.headers["content-type"] == "image/png"
    overlay = Image.open(io.BytesIO(response.content)).convert("RGBA")
    assert overlay.size == (120, 80)
    assert overlay.getpixel((20, 30)) == (217, 72, 15, 255)  # the defect colour inside the region
    assert overlay.getpixel((90, 70))[3] == 0  # transparent outside
    assert client.get(url, headers={"If-None-Match": response.headers["etag"]}).status_code == 304
    assert (
        client.get(f"/api/projects/{anomaly}/images/{items['1.jpg']['id']}/defect-region.png").status_code
        == 404
    )
    assert client.get(f"/api/projects/{anomaly}/images/nope/defect-region.png").status_code == 404


def test_import_folder_can_turn_mask_detection_off(client, pid, folder):
    write_mask(folder / "0.png")
    response = client.post(
        f"/api/projects/{pid}/images/import-folder", json={"path": str(folder), "detect_masks": False}
    )
    job = wait_for(client, response.json()["id"])
    assert job["params"]["detect_masks"] == 0
    assert (job["result"]["counts"]["masks"], job["result"]["counts"]["added"]) == (0, 5)


def test_upload_pairs_masks_and_detection_can_be_off(client, pid, tmp_path, make_image):
    photo = make_image(tmp_path / "a.jpg", seed=1, size=(120, 80)).read_bytes()
    mask = write_mask(tmp_path / "a.png").read_bytes()
    files = [("files", ("a.jpg", photo, "image/jpeg")), ("files", ("a.png", mask, "image/png"))]
    response = client.post(f"/api/projects/{pid}/images/upload", files=files)
    job = wait_for(client, response.json()["id"])
    assert (job["result"]["counts"]["masks"], job["result"]["counts"]["added"]) == (1, 1)
    other = create(client, "Other")
    response = client.post(
        f"/api/projects/{other}/images/upload", files=files, data={"detect_masks": "false"}
    )
    job = wait_for(client, response.json()["id"])
    assert (job["result"]["counts"]["masks"], job["result"]["counts"]["added"]) == (0, 2)


def test_upload_pairs_masks_by_the_relative_paths(client, pid, tmp_path, make_image):
    photo = make_image(tmp_path / "a.jpg", seed=1, size=(120, 80)).read_bytes()
    mask = write_mask(tmp_path / "a.png").read_bytes()
    other = make_image(tmp_path / "b.jpg", seed=2, size=(120, 80)).read_bytes()
    files = [
        ("files", ("a.jpg", photo, "image/jpeg")),
        ("files", ("a.png", mask, "image/png")),
        ("files", ("b.jpg", other, "image/jpeg")),
    ]
    paths = ["set/images/a.jpg", "set\\masks\\a.png", "set/images/b.jpg"]
    response = client.post(f"/api/projects/{pid}/images/upload", files=files, data={"paths": paths})
    job = wait_for(client, response.json()["id"])
    assert (job["result"]["counts"]["masks"], job["result"]["counts"]["added"]) == (1, 2)
    # without the paths the three files share one folder: a.png still pairs by name, as before
    again = create(client, "Again")
    response = client.post(f"/api/projects/{again}/images/upload", files=files[:2])
    job = wait_for(client, response.json()["id"])
    assert job["result"]["counts"]["masks"] == 1


def test_upload_does_not_pair_masks_of_different_folders(client, pid, tmp_path, make_image):
    photo = make_image(tmp_path / "a.jpg", seed=1, size=(120, 80)).read_bytes()
    mask = write_mask(tmp_path / "a.png").read_bytes()
    files = [("files", ("a.jpg", photo, "image/jpeg")), ("files", ("a.png", mask, "image/png"))]
    response = client.post(
        f"/api/projects/{pid}/images/upload", files=files, data={"paths": ["one/a.jpg", "two/a.png"]}
    )
    job = wait_for(client, response.json()["id"])
    assert (job["result"]["counts"]["masks"], job["result"]["counts"]["added"]) == (0, 2)


def test_importing_a_system_folder_is_warned_until_confirmed(client, tmp_path, monkeypatch, make_image):
    pid = client.post("/api/projects", json={"name": "Flowers"}).json()["id"]
    folder = tmp_path / "sysroot"
    make_image(folder / "a.jpg", seed=1)
    monkeypatch.setattr("continuous_learning.core.system_folders.system_roots", lambda: [folder])
    warned = client.post(f"/api/projects/{pid}/images/import-folder", json={"path": str(folder)})
    assert warned.status_code == 409 and warned.json()["code"] == "folder_is_system"
    assert client.get("/api/jobs").json()["jobs"] == []
    allowed = client.post(
        f"/api/projects/{pid}/images/import-folder", json={"path": str(folder), "confirmed": True}
    )
    assert allowed.status_code == 202


def test_a_second_upload_is_refused_while_an_import_is_queued_and_its_files_are_not_kept(
    client, pid, folder, tmp_path, make_image
):
    started, gate = threading.Event(), threading.Event()

    def hold(context):
        started.set()
        assert gate.wait(WAIT)
        return {}

    scheduler = client.app.state.scheduler
    scheduler.submit("demo", hold)
    assert started.wait(WAIT)
    first = import_folder(client, pid, folder)
    assert first.status_code == 202
    data = make_image(tmp_path / "one.png", seed=1).read_bytes()
    refused = client.post(
        f"/api/projects/{pid}/images/upload", files=[("files", ("one.png", data, "image/png"))]
    )
    assert refused.status_code == 409 and refused.json()["code"] == "import_in_progress"
    refused_folder = import_folder(client, pid, folder)
    assert refused_folder.status_code == 409 and refused_folder.json()["code"] == "import_in_progress"
    assert list((client.app.state.workspace.root / "tmp").glob("upload-*")) == []
    gate.set()
    assert wait_for(client, first.json()["id"])["state"] == "done"


def test_most_useful_first_follows_the_order_of_the_suggesting_version(client, pid, folder):
    import_done(client, pid, folder)
    for name in ("A", "B"):
        created = client.post(f"/api/projects/{pid}/types/classification/classes", json={"name": name})
        assert created.status_code == 201, created.text
    url = f"/api/projects/{pid}/images"
    ids = [item["id"] for item in client.get(url).json()["items"]]
    labels = client.app.state.labels
    labels.import_reference(pid, ids[0], "c001", "measure_some")
    labels.suggest_many(
        pid,
        [
            (image, {"class": "c001", "score": 0.5, "level": "uncertain", "model": 1, "run": "r1"})
            for image in ids[:3]
        ],
    )
    params = {"suggested": "true", "sort": "useful", "include_reference": "true"}
    before = client.get(url, params=params).json()
    assert before["order"] == {"ready": False, "model": None}  # no version: the review order, no reason
    assert [item["reason"] for item in before["items"]] == [None, None, None]
    project = client.app.state.projects.path_of(pid)
    number = reserve_number(project)
    write_card(project, number, {"type": "classification"})
    assert client.get(url, params=params).json()["order"] == {"ready": False, "model": number}
    write_order(project, number, [(ids[0], "unsure"), (ids[2], "looks_new"), (ids[1], "odd")])
    page = client.get(url, params=params).json()
    assert page["order"] == {"ready": True, "model": number} and page["total"] == 3
    assert [item["id"] for item in page["items"]] == [ids[2], ids[1], ids[0]]  # the held image last
    assert [item["reason"] for item in page["items"]] == ["looks_new", None, None]
    to_label = client.get(url, params={"suggested": "false", "sort": "useful"}).json()
    assert [item["id"] for item in to_label["items"]] == [ids[3]]  # the held image is not work to do
    plain = client.get(url, params={"sort": "useful"}).json()
    assert plain["order"] is None and all(item["reason"] is None for item in plain["items"])


def test_the_list_without_a_type_reads_the_first_type_of_a_project_without_classification(client):
    boxes = client.post("/api/projects", json={"name": "Boxes", "types": ["detection"]}).json()["id"]
    assert client.get(f"/api/projects/{boxes}/images").status_code == 200
    assert client.get(f"/api/projects/{boxes}/images", params={"type": "classification"}).status_code == 404


def test_list_filters_by_ids_and_composes_with_the_other_filters(client, pid, folder):
    import_done(client, pid, folder)
    url = f"/api/projects/{pid}/images"
    everything = [item["id"] for item in client.get(url).json()["items"]]
    body = client.get(url, params={"ids": f"{everything[2]},{everything[0]}"}).json()
    assert body["total"] == 2 and [item["id"] for item in body["items"]] == [everything[2], everything[0]]
    assert client.get(url, params={"ids": f" {everything[1]} ,, {everything[1]}"}).json()["total"] == 1
    assert client.get(url, params={"ids": "   "}).json()["total"] == 0  # a blank list matches nothing
    assert client.get(url, params={"ids": "i999,nothing"}).json()["total"] == 0  # unknown ids match nothing
    mixed = client.get(url, params={"ids": f"{everything[3]},i999"}).json()
    assert [item["id"] for item in mixed["items"]] == [everything[3]]
    assert client.get(url, params={"ids": everything[0], "state": "labeled"}).json()["total"] == 0
    assert client.get(url, params={"ids": everything[0], "q": "nothing"}).json()["total"] == 0
    assert client.get(url, params={"ids": ",".join(everything), "limit": 1}).json()["total"] == 4


def test_more_than_five_hundred_ids_are_a_422(client, pid, folder):
    import_done(client, pid, folder)
    url = f"/api/projects/{pid}/images"
    many = [f"i{number:04d}" for number in range(501)]
    response = client.get(url, params={"ids": ",".join(many)})
    assert response.status_code == 422 and response.json()["params"] == {"fields": "ids"}
    assert client.get(url, params={"ids": ",".join(many[:500])}).status_code == 200
