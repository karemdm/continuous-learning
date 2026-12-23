import gzip
import os

from fastapi import FastAPI
from fastapi.testclient import TestClient

from continuous_learning.web.static_cache import CachedFiles, pack

BIG = "const value = 1;\n" * 200


def client_for(folder):
    app = FastAPI()
    app.mount("/f", CachedFiles(directory=folder))
    return TestClient(app)


def test_a_text_file_is_served_gzip_and_decodes_to_the_same_bytes(tmp_path):
    (tmp_path / "a.js").write_bytes(BIG.encode())
    client = client_for(tmp_path)
    packed = client.get("/f/a.js", headers={"Accept-Encoding": "gzip"})
    assert packed.headers["content-encoding"] == "gzip" and packed.text == BIG
    assert int(packed.headers["content-length"]) < len(BIG) // 4
    plain = client.get("/f/a.js", headers={"Accept-Encoding": "identity"})
    assert "content-encoding" not in plain.headers and plain.text == BIG
    assert plain.headers["etag"] != packed.headers["etag"]
    assert plain.headers["content-type"].startswith("text/javascript")


def test_a_small_file_and_an_image_are_not_compressed(tmp_path):
    (tmp_path / "small.js").write_bytes(b"x")
    (tmp_path / "big.png").write_bytes(b"\x89PNG" * 1000)
    client = client_for(tmp_path)
    assert "content-encoding" not in client.get("/f/small.js", headers={"Accept-Encoding": "gzip"}).headers
    assert "content-encoding" not in client.get("/f/big.png", headers={"Accept-Encoding": "gzip"}).headers
    assert pack(b"x" * 5000, "image/png") is None
    assert gzip.decompress(pack(b"x" * 5000, "text/css")) == b"x" * 5000


def test_an_unchanged_file_answers_304_for_either_form(tmp_path):
    (tmp_path / "a.js").write_bytes(BIG.encode())
    client = client_for(tmp_path)
    for encoding in ("gzip", "identity"):
        first = client.get("/f/a.js", headers={"Accept-Encoding": encoding})
        again = client.get(
            "/f/a.js", headers={"Accept-Encoding": encoding, "If-None-Match": first.headers["etag"]}
        )
        assert again.status_code == 304 and again.content == b""


def test_a_file_that_changes_is_read_again(tmp_path):
    path = tmp_path / "a.js"
    path.write_bytes(BIG.encode())
    client = client_for(tmp_path)
    assert client.get("/f/a.js").text == BIG
    path.write_bytes((BIG + "const more = 2;\n").encode())
    os.utime(path, ns=(1, 1))
    assert client.get("/f/a.js").text.endswith("const more = 2;\n")


def test_a_missing_file_and_a_path_outside_the_folder_are_not_served(tmp_path):
    (tmp_path.parent / "secret.js").write_bytes(b"secret")
    folder = tmp_path / "pub"
    folder.mkdir()
    client = client_for(folder)
    assert client.get("/f/nothing.js").status_code == 404
    assert client.get("/f/..%2Fsecret.js").status_code == 404


def test_a_file_that_goes_away_is_not_served_from_memory(tmp_path):
    path = tmp_path / "a.js"
    path.write_bytes(BIG.encode())
    client = client_for(tmp_path)
    assert client.get("/f/a.js").status_code == 200
    path.unlink()
    assert client.get("/f/a.js").status_code == 404


def test_head_and_other_methods_keep_the_behaviour_of_static_files(tmp_path):
    (tmp_path / "a.js").write_bytes(BIG.encode())
    client = client_for(tmp_path)
    assert client.head("/f/a.js").status_code == 200
    assert client.post("/f/a.js").status_code == 405
