"""Route that stops the server: only asks the uvicorn server the command line runs to exit."""

import os


class StubServer:
    """Stands in for ``uvicorn.Server``: only the exit flag."""

    should_exit = False


def test_without_a_server_nothing_is_stopped(client):
    answer = client.post("/api/server/stop")
    assert answer.status_code == 202 and answer.json() == {"stopping": False, "pid": None}


def test_the_server_is_asked_to_exit(client):
    server = StubServer()
    client.app.state.server = server
    answer = client.post("/api/server/stop")
    assert answer.status_code == 202 and answer.json() == {"stopping": True, "pid": os.getpid()}
    assert server.should_exit is True


def test_a_page_of_another_site_cannot_stop_the_server(client):
    server = StubServer()
    client.app.state.server = server
    answer = client.post("/api/server/stop", headers={"Origin": "http://elsewhere.example"})
    assert answer.status_code == 403 and answer.json()["code"] == "origin_not_allowed"
    assert server.should_exit is False
