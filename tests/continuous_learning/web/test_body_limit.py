import asyncio

import pytest
from starlette.datastructures import Headers

from continuous_learning.web.body_limit import BodyLimit, declared_size, read_body

LIMIT = 1024


@pytest.fixture
def small(client, monkeypatch):
    """The client of an app whose body limit is ``LIMIT`` bytes."""
    stack = client.app.middleware_stack
    while stack is not None and not isinstance(stack, BodyLimit):
        stack = getattr(stack, "app", None)
    assert stack is not None
    monkeypatch.setattr(stack, "limit", LIMIT)
    return client


def test_a_body_larger_than_the_limit_is_refused_before_the_route(small):
    answer = small.post("/api/projects", json={"name": "x" * (LIMIT * 2)})
    assert answer.status_code == 413 and answer.json()["code"] == "request_too_large"
    assert small.get("/api/projects").json()["projects"] == []


def test_a_body_that_does_not_say_its_size_is_counted(small):
    chunks = (b'{"name": "' + b"x" * 300 + b'"' for _ in range(8))
    answer = small.post("/api/projects", content=chunks, headers={"content-type": "application/json"})
    assert answer.status_code == 413 and answer.json()["code"] == "request_too_large"


def test_a_body_within_the_limit_reaches_the_route(small):
    assert small.post("/api/projects", json={"name": "Flowers"}).status_code == 201


def test_the_refusal_follows_the_language(small):
    answer = small.post("/api/projects", json={"name": "x" * LIMIT * 2}, headers={"accept-language": "pt"})
    assert "requisição" in answer.json()["detail"]


def test_an_upload_of_files_is_left_to_the_parser(small):
    pid = small.post("/api/projects", json={"name": "P"}).json()["id"]
    files = [("files", (f"{n}.jpg", b"x" * LIMIT, "image/jpeg")) for n in range(2)]
    answer = small.post(f"/api/projects/{pid}/images/upload", files=files)
    assert answer.status_code != 413


def test_too_many_files_name_the_limit(client):
    pid = client.post("/api/projects", json={"name": "P"}).json()["id"]
    files = [("files", (f"{n}.jpg", b"x", "image/jpeg")) for n in range(1001)]
    answer = client.post(f"/api/projects/{pid}/images/upload", files=files)
    assert answer.status_code == 413 and answer.json()["code"] == "too_many_files"
    assert answer.json()["params"] == {"limit": 1000} and "1000" in answer.json()["detail"]


def test_declared_size_reads_a_number_only():
    assert declared_size(Headers({"content-length": "12"})) == 12
    assert declared_size(Headers({"content-length": "-1"})) is None
    assert declared_size(Headers({})) is None


MORE = {"type": "http.request", "body": b"ab", "more_body": True}
LAST = {"type": "http.request", "body": b"ab", "more_body": False}


class Parts:
    """A receive channel that hands out the given messages in order."""

    def __init__(self, messages):
        self.queue = list(messages)

    async def __call__(self):
        return self.queue.pop(0)


def test_read_body_stops_past_the_limit_and_keeps_a_body_within_it():
    assert asyncio.run(read_body(Parts([MORE, MORE, LAST]), 5)) is None
    assert asyncio.run(read_body(Parts([MORE, LAST]), 5)) == [MORE, LAST]
