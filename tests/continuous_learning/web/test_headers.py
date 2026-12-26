import re
from pathlib import Path

from continuous_learning.web import headers

STATIC = "src/continuous_learning/web"


def test_the_page_carries_the_security_headers(client):
    response = client.get("/")
    assert response.status_code == 200
    for name, value in headers.SECURITY_HEADERS.items():
        assert response.headers[name] == value
    assert "frame-ancestors 'none'" in response.headers["Content-Security-Policy"]


def test_the_api_a_script_and_an_error_carry_them_too(client):
    for path in ("/api/projects", "/static/js/main.js", "/api/projects/p9999"):
        response = client.get(path)
        assert response.headers["X-Frame-Options"] == "DENY"
        assert response.headers["Cross-Origin-Resource-Policy"] == "same-origin"  # not embedded elsewhere


def test_a_header_a_route_set_is_kept(client):
    pid = client.post("/api/projects", json={"name": "Tiles"}).json()["id"]
    response = client.get(f"/api/projects/{pid}")
    assert response.headers.get_list("X-Content-Type-Options") == ["nosniff"]


def test_the_refusal_of_the_guard_carries_them(client):
    response = client.get("/api/projects", headers={"Host": "evil.example:80"})
    assert response.status_code == 403
    assert response.headers["X-Frame-Options"] == "DENY"


def test_the_templates_have_no_inline_script_style_or_handler():
    for path in Path(STATIC, "templates").rglob("*.html"):
        text = path.read_text(encoding="utf-8")
        # a JSON data block is never run, so the script policy has nothing to allow for it
        assert not re.search(r"<script(?![^>]*\b(?:src=|type=\"application/json\"))[^>]*>", text), path
        assert not re.search(r"<style\b|\sstyle=|\son[a-z]+=", text), path
