"""Tests of images_import_api."""

import threading

import pytest
from PIL import Image
from tests.continuous_learning.web.conftest import wait_for_job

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


def test_import_folder_queues_a_job_whose_result_has_the_counts(client, pid, folder):
    (folder / "copy.jpg").write_bytes((folder / "0.jpg").read_bytes())
    (folder / "broken.png").write_bytes(b"not an image")
    (folder / "readme.txt").write_text("x", encoding="utf-8")
    response = import_folder(client, pid, folder)
    assert response.status_code == 202
    queued = response.json()
    assert queued["kind"] == "import_images" and queued["project"] == pid
    assert queued["state"] in ("queued", "running", "done")
    job = wait_for_job(client, queued["id"])
    assert job["state"] == "done" and job["progress"] == {
        "done": 6,
        "total": 6,
        "unit": "items",
        "phase": None,
    }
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
    result = wait_for_job(client, queued["id"])["result"]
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


def write_mask(path, size=(120, 80)):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("L", size, 0).save(path)
    return path


def test_upload_pairs_masks_and_detection_can_be_off(client, pid, tmp_path, make_image):
    photo = make_image(tmp_path / "a.jpg", seed=1, size=(120, 80)).read_bytes()
    mask = write_mask(tmp_path / "a.png").read_bytes()
    files = [("files", ("a.jpg", photo, "image/jpeg")), ("files", ("a.png", mask, "image/png"))]
    response = client.post(f"/api/projects/{pid}/images/upload", files=files)
    job = wait_for_job(client, response.json()["id"])
    assert (job["result"]["counts"]["masks"], job["result"]["counts"]["added"]) == (1, 1)
    other = create(client, "Other")
    response = client.post(
        f"/api/projects/{other}/images/upload", files=files, data={"detect_masks": "false"}
    )
    job = wait_for_job(client, response.json()["id"])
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
    job = wait_for_job(client, response.json()["id"])
    assert (job["result"]["counts"]["masks"], job["result"]["counts"]["added"]) == (1, 2)
    # without the paths the three files share one folder: a.png still pairs by name, as before
    again = create(client, "Again")
    response = client.post(f"/api/projects/{again}/images/upload", files=files[:2])
    job = wait_for_job(client, response.json()["id"])
    assert job["result"]["counts"]["masks"] == 1


def test_upload_does_not_pair_masks_of_different_folders(client, pid, tmp_path, make_image):
    photo = make_image(tmp_path / "a.jpg", seed=1, size=(120, 80)).read_bytes()
    mask = write_mask(tmp_path / "a.png").read_bytes()
    files = [("files", ("a.jpg", photo, "image/jpeg")), ("files", ("a.png", mask, "image/png"))]
    response = client.post(
        f"/api/projects/{pid}/images/upload", files=files, data={"paths": ["one/a.jpg", "two/a.png"]}
    )
    job = wait_for_job(client, response.json()["id"])
    assert (job["result"]["counts"]["masks"], job["result"]["counts"]["added"]) == (0, 2)


def test_files_of_the_same_name_from_two_folders_say_their_folder(client, pid, tmp_path, make_image):
    first = make_image(tmp_path / "a.jpg", seed=1, size=(120, 80)).read_bytes()
    second = make_image(tmp_path / "b.jpg", seed=2, size=(120, 80)).read_bytes()
    files = [("files", ("a.jpg", first, "image/jpeg")), ("files", ("a.jpg", second, "image/jpeg"))]
    paths = ["day1\\a.jpg", "day2/a.jpg"]
    response = client.post(f"/api/projects/{pid}/images/upload", files=files, data={"paths": paths})
    wait_for_job(client, response.json()["id"])
    listed = client.get(f"/api/projects/{pid}/images").json()["items"]
    assert sorted(item["folder"] for item in listed) == ["day1", "day2"]
    assert {item["name"] for item in listed} == {"a.jpg"}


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
    assert wait_for_job(client, first.json()["id"])["state"] == "done"


def test_a_path_pasted_with_quotes_around_it_is_imported(client, pid, folder):
    # Windows Explorer "Copy as path" puts double quotes around the path
    response = import_folder(client, pid, f' "{folder}"\n')
    assert response.status_code == 202, response.text
    assert wait_for_job(client, response.json()["id"])["result"]["counts"]["added"] == 4


def test_the_data_folder_of_the_app_is_not_imported(client, pid):
    inside = client.app.state.workspace.root
    (inside / "cache").mkdir(exist_ok=True)
    for path in (inside, inside / "cache"):
        response = import_folder(client, pid, path)
        assert response.status_code == 422 and response.json()["code"] == "export_folder_inside_workspace"
