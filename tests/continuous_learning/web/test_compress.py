import json

from continuous_learning.core.errors import texts
from continuous_learning.web.compress import wants_json

JSON = {"Accept": "application/json"}


def scope(path, accept):
    return {"type": "http", "path": path, "headers": [(b"accept", accept.encode())]}


def test_only_a_request_under_api_that_accepts_json_is_compressed():
    assert wants_json(scope("/api/projects", "application/json"))
    assert wants_json(scope("/api/projects", "application/json, text/plain, */*"))
    assert not wants_json(scope("/api/images/x/thumb", "image/avif,image/webp,*/*"))
    assert not wants_json(scope("/static/js/main.js", "application/json"))
    assert not wants_json({"type": "http", "path": "/api/projects", "headers": []})


def test_a_big_json_answer_is_gzip_and_decodes_to_the_same_texts(client):
    answer = client.get("/api/i18n/en", headers=JSON)
    assert answer.headers["content-encoding"] == "gzip" and "Accept-Encoding" in answer.headers["vary"]
    assert int(answer.headers["content-length"]) < len(json.dumps(texts("en"))) // 3
    assert answer.json() == texts("en")


def test_a_small_answer_a_non_json_request_and_a_client_without_gzip_are_left_alone(client):
    assert "content-encoding" not in client.get("/api/health", headers=JSON).headers
    assert "content-encoding" not in client.get("/api/i18n/en", headers={"Accept": "*/*"}).headers
    plain = client.get("/api/i18n/en", headers={**JSON, "Accept-Encoding": "identity"})
    assert "content-encoding" not in plain.headers and plain.json() == texts("en")


def test_the_security_headers_are_kept_on_a_compressed_answer(client):
    answer = client.get("/api/i18n/en", headers=JSON)
    assert answer.headers["x-content-type-options"] == "nosniff"
