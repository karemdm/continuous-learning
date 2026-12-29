"""The JSON-lines protocol on the worker side: the only module shared by the server and the workers.

It uses the standard library only, because it runs in the ML Python, which may be another environment than
the server's. A worker writes one JSON object per line on stdout (``Session`` does it, a family never writes
lines itself). The server asks a worker to stop by creating the file named in ``spec["cancel_file"]``: a file
works the same on every system, where a thread blocked on a stdin pipe can stall the whole process on Windows.
"""

import io
import json
import os
import sys
import threading
import time
from datetime import UTC, datetime
from typing import Any, TextIO

PROTOCOL_VERSION = 1

HELLO = "hello"
PROGRESS = "progress"
LOG = "log"
WARNING = "warning"
SEGMENT = "segment"
EPOCH = "epoch"
DONE = "done"
ERROR = "error"
REPLY = "reply"  # the answer to one request of a worker in ``serve`` mode
HEARTBEAT = "heartbeat"
MESSAGE_TYPES: tuple[str, ...] = (
    HELLO,
    PROGRESS,
    LOG,
    WARNING,
    SEGMENT,
    EPOCH,
    DONE,
    ERROR,
    REPLY,
    HEARTBEAT,
)

CANCEL_FILE = "cancel"  # created in the run folder to ask the worker to stop
STOP_FILE = "stop"  # created in the run folder to ask a training to stop and keep its best epoch

PROGRESS_INTERVAL = 0.5  # seconds between two progress lines (the first and the last always go)


def timestamp() -> str:
    """Give the time of a line.

    Returns:
        The UTC time in ISO 8601 with milliseconds.
    """
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def encode(kind: str, job: str, fields: dict[str, Any]) -> str:
    """Build one protocol line.

    Args:
        kind: the message type, one of ``MESSAGE_TYPES``.
        job: the job id.
        fields: the fields of the type.

    Returns:
        The JSON text, without the newline.

    Raises:
        ValueError: if the type is unknown.
    """
    if kind not in MESSAGE_TYPES:
        raise ValueError(f"unknown message type {kind}")
    line = {"v": PROTOCOL_VERSION, "type": kind, "job": job, "ts": timestamp(), **fields}
    return json.dumps(line, ensure_ascii=False, separators=(",", ":"))


class Session:
    """What a family gets: progress, logs and the cancel check, written as protocol lines.

    ``start_heartbeat`` adds a daemon thread that writes a ``heartbeat`` line at a fixed interval, so the
    server knows the process is alive while one long step (a forward pass on a slow CPU) writes nothing else.
    Every write, from any thread, goes through one lock.

    Args:
        job: the job id written in every line.
        out: where the lines go (stdout).
        cancel_file: the file whose existence asks the worker to stop; None never asks.
        stop_file: the file whose existence asks a training to stop and keep what it has; None never asks.
    """

    def __init__(
        self, job: str, out: TextIO, cancel_file: str | None = None, stop_file: str | None = None
    ) -> None:
        self.job = job
        self._out = out
        self._cancel_file = cancel_file
        self._stop_file = stop_file
        self._lock = threading.Lock()
        self._cancel = threading.Event()
        self._last_progress = 0.0
        self._last_phase = ""
        self._heart_stopped = threading.Event()
        self._heart: threading.Thread | None = None

    def start_heartbeat(self, interval: float) -> None:
        """Write a ``heartbeat`` line every ``interval`` seconds on a daemon thread until ``stop_heartbeat``.

        Args:
            interval: seconds between two heartbeat lines; 0 or less writes none.
        """
        if interval <= 0 or self._heart is not None:
            return
        self._heart = threading.Thread(target=self._beat, args=(interval,), name="heartbeat", daemon=True)
        self._heart.start()

    def stop_heartbeat(self) -> None:
        """Stop the heartbeat lines; none is written after this returns (the final line comes last)."""
        with self._lock:
            self._heart_stopped.set()

    def _beat(self, interval: float) -> None:
        """Write heartbeat lines until the heartbeat is stopped or the output is closed.

        Args:
            interval: seconds between two lines.
        """
        while not self._heart_stopped.wait(interval):
            with self._lock:
                if self._heart_stopped.is_set():
                    return
                try:
                    self._out.write(encode(HEARTBEAT, self.job, {}) + "\n")
                    self._out.flush()
                except (OSError, ValueError):  # the server closed the pipe: nothing left to tell
                    return

    def send(self, kind: str, **fields: Any) -> None:
        """Write one line and flush it.

        Args:
            kind: the message type.
            **fields: its fields.
        """
        line = encode(kind, self.job, fields)
        with self._lock:
            self._out.write(line + "\n")
            self._out.flush()

    def progress(self, phase: str, done: int, total: int, unit: str | None = None, kept: int = 0) -> None:
        """Report progress; a phase drops lines closer than ``PROGRESS_INTERVAL``, but not its first or last.

        Args:
            phase: what is being done (``embed``, ``self_check``...).
            done: units done.
            total: units in all.
            unit: what the units count (``images``, ``batches``, ``steps``); None leaves it out (``items``).
            kept: units of ``done`` an earlier attempt of the job finished (a job that resumed after a
                restart); 0 leaves it out.
        """
        now = time.monotonic()
        recent = now - self._last_progress < PROGRESS_INTERVAL and self._last_progress
        if done < total and recent and phase == self._last_phase:
            return
        self._last_progress = now
        self._last_phase = phase
        extra: dict[str, Any] = {} if unit is None else {"unit": unit}
        if kept > 0:
            extra["kept"] = kept
        self.send(PROGRESS, phase=phase, done=done, total=total, **extra)

    def log(self, message: str) -> None:
        """Write an informative line.

        Args:
            message: the text (English, for the log).
        """
        self.send(LOG, message=message)

    def warning(self, code: str, message: str, params: dict[str, Any] | None = None) -> None:
        """Write a warning that does not stop the job (a bad image, for example).

        Args:
            code: the warning code.
            message: the text (English, for the log).
            params: values for the text of the code.
        """
        self.send(WARNING, code=code, message=message, params=params or {})

    def segment(self, path: str, ids_path: str, count: int) -> None:
        """Announce an embedding segment written and committed.

        Args:
            path: the vectors file, relative to the run folder.
            ids_path: the ids file, relative to the run folder.
            count: the number of vectors.
        """
        self.send(SEGMENT, path=path, ids_path=ids_path, count=count)

    def epoch(self, epoch: int, epochs: int, metrics: dict[str, Any]) -> None:
        """Report the end of a training epoch.

        Args:
            epoch: the epoch that ended, from 1.
            epochs: the most epochs the training can run.
            metrics: what was measured (``loss``, ``val_macro_f1``, ``val_accuracy``, ``seconds``...).
        """
        self.send(EPOCH, epoch=epoch, epochs=epochs, metrics=metrics)

    def cancelled(self) -> bool:
        """Tell whether the server asked the worker to stop.

        Returns:
            True once the cancel file exists (or ``request_cancel`` was called); it stays True.
        """
        if not self._cancel.is_set() and self._cancel_file and os.path.exists(self._cancel_file):
            self._cancel.set()
        return self._cancel.is_set()

    def stopping(self) -> bool:
        """Tell whether a training should end now: the server asked to cancel it or to stop and keep its best.

        Returns:
            True once the cancel file or the stop file exists.
        """
        return self.cancelled() or bool(self._stop_file and os.path.exists(self._stop_file))

    def request_cancel(self) -> None:
        """Mark the session as cancelled from inside the worker."""
        self._cancel.set()


def stdout_session(job: str, cancel_file: str | None, stop_file: str | None = None) -> Session:
    """Open the session of a worker process on its stdout.

    Args:
        job: the job id.
        cancel_file: the file that asks the worker to stop, from the spec.
        stop_file: the file that asks a training to stop and keep its best epoch, from the spec.

    Returns:
        The session.
    """
    stream = sys.stdout
    if isinstance(stream, io.TextIOWrapper):
        stream.reconfigure(encoding="utf-8", newline="\n")
    return Session(job, stream, cancel_file, stop_file)


def process_id() -> int:
    """Give the id of this process (written in ``hello``).

    Returns:
        The pid.
    """
    return os.getpid()
