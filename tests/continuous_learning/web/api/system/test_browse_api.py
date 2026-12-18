import pytest

from continuous_learning.core import folder_browse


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
