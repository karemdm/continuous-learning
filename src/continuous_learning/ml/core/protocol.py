"""The worker protocol on the server side: parse and validate each JSON line a worker writes.

The message types and the version come from ``ml/workers/_protocol.py``, the module the workers write with,
so both sides always agree. Every line is one JSON object with ``v`` (the protocol version), ``type``, ``job``
and ``ts`` plus the fields of its type:

| type | fields |
|---|---|
| ``hello`` | ``protocol`` int, ``pid`` int, ``device`` str (also ``python``, ``threads``, ``family``...) |
| ``progress`` | ``phase`` str, ``done`` int, ``total`` int |
| ``log`` | ``message`` str |
| ``warning`` | ``code`` str, ``message`` str, ``params`` object |
| ``segment`` | ``path`` str, ``ids_path`` str, ``count`` int |
| ``epoch`` | ``epoch`` int, ``epochs`` int, ``metrics`` object (``loss``, ``val_macro_f1``...) |
| ``done`` | ``result`` object |
| ``error`` | ``code`` str, ``params`` object, ``message`` str, ``fatal`` bool |
| ``reply`` | ``request`` int, ``result`` object (the answer to one request of a worker in ``serve`` mode) |
| ``heartbeat`` | none (the process is alive) |
"""

import json
from dataclasses import dataclass, field
from typing import Any

from continuous_learning.ml.workers._protocol import (
    CANCEL_FILE,
    DONE,
    EPOCH,
    ERROR,
    HEARTBEAT,
    HELLO,
    LOG,
    MESSAGE_TYPES,
    PROGRESS,
    PROTOCOL_VERSION,
    REPLY,
    SEGMENT,
    STOP_FILE,
    WARNING,
)

__all__ = [
    "CANCEL_FILE",
    "DONE",
    "EPOCH",
    "ERROR",
    "HEARTBEAT",
    "HELLO",
    "LOG",
    "MAX_LINE_BYTES",
    "MESSAGE_TYPES",
    "PROGRESS",
    "PROTOCOL_VERSION",
    "REPLY",
    "SEGMENT",
    "STOP_FILE",
    "WARNING",
    "Message",
    "ProtocolError",
    "parse_line",
]

MAX_LINE_BYTES = 1_000_000  # large payloads travel as files, never in a line

# The fields each type must have, with their JSON type (bool is not accepted where int is asked).
REQUIRED: dict[str, dict[str, type]] = {
    HELLO: {"protocol": int, "pid": int, "device": str},
    PROGRESS: {"phase": str, "done": int, "total": int},
    LOG: {"message": str},
    WARNING: {"code": str, "message": str, "params": dict},
    SEGMENT: {"path": str, "ids_path": str, "count": int},
    EPOCH: {"epoch": int, "epochs": int, "metrics": dict},
    DONE: {"result": dict},
    ERROR: {"code": str, "params": dict, "message": str, "fatal": bool},
    REPLY: {"request": int, "result": dict},
    HEARTBEAT: {},
}


class ProtocolError(Exception):
    """A line does not follow the protocol (the runner stops the worker with ``worker_protocol``).

    Args:
        reason: what is wrong, in English, for the log and the error params.
    """

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class Message:
    """One validated line.

    Attributes:
        type: the message type.
        job: the job id the worker wrote.
        ts: the time the worker wrote.
        fields: every other field of the line.
    """

    type: str
    job: str
    ts: str
    fields: dict[str, Any] = field(default_factory=dict)


def _check_type(value: Any, expected: type) -> bool:
    """Compare a JSON value with the type a field needs.

    Args:
        value: the value read.
        expected: ``int``, ``str``, ``bool`` or ``dict``.

    Returns:
        True when it matches; a boolean never counts as an integer.
    """
    if expected is int:
        return isinstance(value, int) and not isinstance(value, bool)
    return isinstance(value, expected)


def parse_line(raw: bytes | str) -> Message:
    """Parse and validate one line written by a worker.

    Args:
        raw: the line, with or without its newline.

    Returns:
        The message.

    Raises:
        ProtocolError: if the line is too long, not UTF-8, not a JSON object, of another protocol version, of
            an unknown type, or misses a field of its type.
    """
    if len(raw) > MAX_LINE_BYTES:
        raise ProtocolError(f"line longer than {MAX_LINE_BYTES} bytes")
    try:
        text = raw.decode("utf-8") if isinstance(raw, bytes) else raw
        data = json.loads(text)
    except (UnicodeDecodeError, ValueError) as error:
        raise ProtocolError("line is not JSON") from error
    if not isinstance(data, dict):
        raise ProtocolError("line is not a JSON object")
    if data.get("v") != PROTOCOL_VERSION:
        raise ProtocolError(f"protocol version {data.get('v')!r}, expected {PROTOCOL_VERSION}")
    kind = data.get("type")
    if kind not in MESSAGE_TYPES:
        raise ProtocolError(f"unknown message type {kind!r}")
    for name, expected in REQUIRED[kind].items():
        if not _check_type(data.get(name), expected):
            raise ProtocolError(f"{kind}: field {name} missing or not {expected.__name__}")
    fields = {key: value for key, value in data.items() if key not in ("v", "type", "job", "ts")}
    return Message(type=kind, job=str(data.get("job", "")), ts=str(data.get("ts", "")), fields=fields)
