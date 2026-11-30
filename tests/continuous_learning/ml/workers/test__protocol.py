import io
import json

import pytest

from continuous_learning.ml.workers import _protocol
from continuous_learning.ml.workers._protocol import Session, encode


def lines(out):
    return [json.loads(text) for text in out.getvalue().splitlines()]


def test_encode_refuses_an_unknown_type():
    with pytest.raises(ValueError):
        encode("shout", "j1", {})


def test_a_session_writes_one_line_per_message():
    out = io.StringIO()
    session = Session("j1", out)
    session.log("hi")
    session.warning("bad_image", "cannot read", {"image": "a"})
    session.segment("s.npy", "s.json", 2)
    session.epoch(1, 3, {"loss": 0.25, "val_macro_f1": 0.5})
    session.send(_protocol.DONE, result={})
    types = [line["type"] for line in lines(out)]
    assert types == ["log", "warning", "segment", "epoch", "done"]
    assert lines(out)[3]["metrics"] == {"loss": 0.25, "val_macro_f1": 0.5} and lines(out)[3]["epochs"] == 3
    assert all(line["v"] == _protocol.PROTOCOL_VERSION and line["job"] == "j1" for line in lines(out))


def test_progress_is_throttled_but_the_last_one_always_goes():
    out = io.StringIO()
    session = Session("j1", out)
    for done in range(1, 101):
        session.progress("embed", done, 100)
    written = [line for line in lines(out) if line["type"] == "progress"]
    assert written[0]["done"] == 1
    assert written[-1]["done"] == 100
    assert len(written) < 10


def test_cancel_comes_from_the_cancel_file(tmp_path):
    flag = tmp_path / "cancel"
    session = Session("j1", io.StringIO(), str(flag))
    assert session.cancelled() is False
    flag.touch()
    assert session.cancelled() is True
    flag.unlink()
    assert session.cancelled() is True  # once asked, it stays asked


def test_a_session_without_cancel_file_is_cancelled_only_from_inside():
    session = Session("j1", io.StringIO())
    assert session.cancelled() is False
    session.request_cancel()
    assert session.cancelled() is True


def test_process_id_and_stdout_session():
    assert _protocol.process_id() > 0
    assert isinstance(_protocol.stdout_session("j1", None), Session)
