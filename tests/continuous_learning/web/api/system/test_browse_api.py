import pytest

from continuous_learning.core import folder_browse
from continuous_learning.core.quick_places import Place
from continuous_learning.web.api.system import browse_api


@pytest.fixture
def tree(tmp_path, monkeypatch):
    tmp_path = tmp_path / "browse"
    tmp_path.mkdir()
    (tmp_path / "photos").mkdir()
    (tmp_path / ".secret").mkdir()
    (tmp_path / "labels.csv").write_text("a\n", encoding="utf-8")
    monkeypatch.setattr(folder_browse, "list_drives", lambda: [])
    return tmp_path


def test_a_folder_is_listed_with_its_subfolders_only(client, tree):
    body = client.get("/api/browse", params={"path": str(tree)}).json()
    assert [(item["name"], item["kind"]) for item in body["entries"]] == [("photos", "folder")]
    assert body["parent"] and not body["truncated"]


def test_a_folder_pasted_with_quotes_around_it_is_listed(client, tree):
    body = client.get("/api/browse", params={"path": f' "{tree}" '}).json()
    assert [item["name"] for item in body["entries"]] == ["photos"]


def test_csv_files_are_listed_when_asked(client, tree):
    body = client.get("/api/browse", params={"path": str(tree), "files": "csv"}).json()
    assert [item["name"] for item in body["entries"]] == ["photos", "labels.csv"]


def test_an_unknown_kind_of_file_is_refused(client, tree):
    assert client.get("/api/browse", params={"path": str(tree), "files": "exe"}).status_code == 422


def test_a_missing_or_relative_folder_is_a_clear_error(client, tree):
    for bad in (str(tree / "nope"), "relative"):
        answer = client.get("/api/browse", params={"path": bad})
        assert answer.status_code == 422 and answer.json()["code"] == "folder_not_found"


def test_no_path_starts_at_the_home_folder(client, tree):
    assert client.get("/api/browse").json()["path"]


def test_zip_files_are_listed_when_asked(client, tree):
    (tree / "flowers.zip").write_bytes(b"x")
    body = client.get("/api/browse", params={"path": str(tree), "files": "zip"}).json()
    assert [item["name"] for item in body["entries"]] == ["photos", "flowers.zip"]


def test_a_listing_says_whether_the_folder_is_empty(client, tree):
    assert client.get("/api/browse", params={"path": str(tree)}).json()["empty"] is False
    assert client.get("/api/browse", params={"path": str(tree / "photos")}).json()["empty"] is True


def test_a_new_folder_is_made_in_the_folder_browsed(client, tree):
    answer = client.post("/api/browse/folder", json={"parent": f'"{tree}"', "name": "run 1"})
    assert answer.status_code == 201 and answer.json()["path"] == str(tree.resolve() / "run 1")
    assert (tree / "run 1").is_dir()


def test_a_new_folder_is_refused_with_a_clear_code(client, tree):
    workspace = client.app.state.projects.workspace.root
    cases = [
        ({"parent": str(tree), "name": "../up"}, 422, "folder_name_invalid"),
        ({"parent": str(tree), "name": "photos"}, 409, "folder_exists"),
        ({"parent": str(tree / "nope"), "name": "new"}, 422, "folder_not_found"),
        ({"parent": str(workspace), "name": "new"}, 422, "export_folder_inside_workspace"),
    ]
    for body, status, code in cases:
        answer = client.post("/api/browse/folder", json=body)
        assert (answer.status_code, answer.json()["code"]) == (status, code)
    assert not (tree.parent / "up").exists() and not (workspace / "new").exists()


def test_files_carry_their_size_and_time(client, tree):
    body = client.get("/api/browse", params={"path": str(tree), "files": "csv"}).json()
    folder, csv = body["entries"]
    assert folder["size"] is None and folder["modified"]
    assert csv["size"] == (tree / "labels.csv").stat().st_size


def test_the_quick_places_are_listed(client, tree, monkeypatch):
    monkeypatch.setattr(browse_api, "quick_places", lambda: [Place("home", "me", str(tree))])
    expected = {"places": [{"key": "home", "name": "me", "path": str(tree)}]}
    assert client.get("/api/browse/places").json() == expected
