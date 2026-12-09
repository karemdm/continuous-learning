import json

import pytest

from continuous_learning.ml.core import protocol
from continuous_learning.ml.core.protocol import MAX_LINE_BYTES, ProtocolError, parse_line
from continuous_learning.ml.workers import _protocol


def line(**fields):
    return json.dumps({"v": 1, "job": "j0001", "ts": "t", **fields})


def test_the_server_and_the_workers_share_the_version_and_the_types():
    assert protocol.PROTOCOL_VERSION == _protocol.PROTOCOL_VERSION
    assert set(protocol.REQUIRED) == set(_protocol.MESSAGE_TYPES)


def test_a_line_written_by_a_worker_parses_back():
    raw = _protocol.encode("progress", "j0007", {"phase": "embed", "done": 3, "total": 9})
    message = parse_line(raw.encode("utf-8") + b"\n")
    assert message.type == "progress"
    assert message.job == "j0007"
    assert message.fields == {"phase": "embed", "done": 3, "total": 9}
    assert message.ts


@pytest.mark.parametrize(
    ("raw", "reason"),
    [
        (b"not json", "not JSON"),
        (b"\xff\xfe", "not JSON"),
        (b"[1, 2]", "not a JSON object"),
        (json.dumps({"v": 2, "type": "log", "message": "x"}).encode(), "protocol version 2"),
        (line(type="shout"), "unknown message type"),
        (line(type="progress", phase="embed", done="3", total=9), "field done"),
        (line(type="progress", phase="embed", done=True, total=9), "field done"),
        (line(type="done"), "field result"),
        (line(type="error", code="x", params={}, message="m"), "field fatal"),
    ],
)
def test_malformed_lines_are_refused_with_a_reason(raw, reason):
    with pytest.raises(ProtocolError) as caught:
        parse_line(raw)
    assert reason in caught.value.reason


def test_a_line_too_long_is_refused():
    with pytest.raises(ProtocolError, match="longer"):
        parse_line(b"x" * (MAX_LINE_BYTES + 1))


def test_every_type_parses_with_its_fields():
    samples = {
        "hello": {"protocol": 1, "pid": 4, "device": "cpu"},
        "progress": {"phase": "p", "done": 0, "total": 0},
        "log": {"message": "m"},
        "warning": {"code": "bad_image", "message": "m", "params": {}},
        "segment": {"path": "a.npy", "ids_path": "a.json", "count": 2},
        "epoch": {"epoch": 1, "epochs": 5, "metrics": {"loss": 0.5}},
        "done": {"result": {}},
        "reply": {"request": 3, "result": {"masks": []}},
        "error": {"code": "c", "params": {}, "message": "m", "fatal": True},
    }
    for kind, fields in samples.items():
        assert parse_line(line(type=kind, **fields)).fields == fields
