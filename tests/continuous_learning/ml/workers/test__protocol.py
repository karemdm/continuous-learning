import io
import json
import threading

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


class Waiting(io.StringIO):
    """A stream that tells when it has received a number of lines."""

    def __init__(self, lines_wanted):
        super().__init__()
        self.wanted = lines_wanted
        self.ready = threading.Event()

    def write(self, text):
        written = super().write(text)
        if self.getvalue().count("\n") >= self.wanted:
            self.ready.set()
        return written


def test_the_heartbeat_writes_lines_until_it_is_stopped():
    out = Waiting(3)
    session = Session("j1", out)
    session.start_heartbeat(0.01)
    assert out.ready.wait(30)
    session.stop_heartbeat()
    session.send(_protocol.DONE, result={})
    written = lines(out)
    assert {line["type"] for line in written[:-1]} == {"heartbeat"}
    assert written[-1]["type"] == "done"  # nothing comes after the final line


def test_a_heartbeat_interval_of_zero_writes_nothing():
    out = io.StringIO()
    session = Session("j1", out)
    session.start_heartbeat(0)
    session.stop_heartbeat()
    assert out.getvalue() == ""


def test_progress_is_throttled_but_the_last_one_always_goes():
    out = io.StringIO()
    session = Session("j1", out)
    for done in range(1, 101):
        session.progress("embed", done, 100)
    written = [line for line in lines(out) if line["type"] == "progress"]
    assert written[0]["done"] == 1
    assert written[-1]["done"] == 100
    assert len(written) < 10


def test_the_first_progress_of_a_new_phase_always_goes():
    out = io.StringIO()
    session = Session("j1", out)
    session.progress("embed", 1, 10)
    session.progress("embed", 2, 10)
    session.progress("train", 3, 10, "steps", kept=3)
    written = [(line["phase"], line["done"]) for line in lines(out) if line["type"] == "progress"]
    assert written == [("embed", 1), ("train", 3)]


def test_progress_names_its_unit_only_when_given():
    out = io.StringIO()
    session = Session("j1", out)
    session.progress("train", 1, 1, "batches")
    session.progress("export", 2, 2)
    written = [line for line in lines(out) if line["type"] == "progress"]
    assert written[0]["unit"] == "batches" and "unit" not in written[1]


def test_cancel_comes_from_the_cancel_file(tmp_path):
    flag = tmp_path / "cancel"
    session = Session("j1", io.StringIO(), str(flag))
    assert session.cancelled() is False
    flag.touch()
    assert session.cancelled() is True
    flag.unlink()
    assert session.cancelled() is True  # once asked, it stays asked


def test_a_stop_file_asks_a_training_to_stop_but_is_not_a_cancel(tmp_path):
    stop = tmp_path / "stop"
    session = Session("j1", io.StringIO(), None, str(stop))
    assert session.stopping() is False
    stop.touch()
    assert session.stopping() is True and session.cancelled() is False
    assert Session("j1", io.StringIO()).stopping() is False


def test_a_session_without_cancel_file_is_cancelled_only_from_inside():
    session = Session("j1", io.StringIO())
    assert session.cancelled() is False
    session.request_cancel()
    assert session.cancelled() is True


def test_process_id_and_stdout_session():
    assert _protocol.process_id() > 0
    assert isinstance(_protocol.stdout_session("j1", None), Session)
