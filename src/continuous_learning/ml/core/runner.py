"""Run one worker subprocess and follow it line by line, with a watchdog and cancel.

``run_worker`` writes ``spec.json`` in the run folder, starts ``<ml_python> -u ml/workers/run.py spec.json``
and reads its stdout as protocol lines (``ml/core/protocol.py``) on a reader thread, so the main loop can
watch the time. stderr goes to a log file. Outcomes:

- ``done`` -> the result (``cancelled`` is true when the worker stopped early after a cancel).
- ``error`` with ``fatal`` -> the ``AppError`` of its code when the code is registered, else ``worker_error``.
- no line for ``Limits.heartbeat`` seconds -> the process tree is stopped and ``worker_timeout`` is raised.
  The worker writes a ``heartbeat`` line every ``Limits.beat`` seconds from a thread of its own, so a long
  step (one forward pass on a slow CPU) does not count as silence. A gap longer than ``Limits.heartbeat``
  between two turns of the watchdog itself (the computer slept, so the worker was frozen too) does not count
  as silence or stall either.
- more than ``Limits.max_seconds`` since the start (``job_max_minutes`` of the settings of the workspace,
  ``core/app_settings.py``; 0 for no limit) -> the process tree is stopped and ``worker_time_limit`` is
  raised.
- an out-of-memory error, reported or in the last log lines of a crash -> ``worker_out_of_memory``, or
  ``worker_out_of_gpu_memory`` when the memory of the GPU ran out.
- only ``heartbeat`` lines for ``Limits.stall`` seconds -> the worker is alive but stuck: the process tree is
  stopped and ``worker_stalled`` is raised.
- a malformed line -> the process tree is stopped and ``worker_protocol`` is raised
  (``worker_protocol_mismatch`` when ``hello`` names another protocol version).
- the process ends without ``done`` or ``error`` -> ``worker_crashed`` with the last log lines, tokens masked.
- an operation an earlier attempt of the job ended (``fit``) -> its kept answer, with no worker
  (``ml/core/kept_phase.py``).
- cancel (``context.cancelled()``) -> the file ``cancel`` is created in the run folder (the worker checks it
  between steps); a worker that has not ended ``Limits.cancel_grace`` seconds later is stopped with its whole
  process tree (``psutil``). The worker's stdin is not used.
"""

import json
import logging
import os
import queue
import re
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Protocol

import psutil

from continuous_learning.core.app_settings import job_max_seconds
from continuous_learning.core.errors import ERROR_CODES, AppError
from continuous_learning.core.errors_ml import (
    WorkerCrashed,
    WorkerError,
    WorkerOutOfMemory,
    WorkerProtocol,
    WorkerProtocolMismatch,
    WorkerStalled,
    WorkerTimeLimit,
    WorkerTimeout,
)
from continuous_learning.core.job import UNIT_ITEMS
from continuous_learning.core.phases import LOAD, announce
from continuous_learning.core.storage import JsonObject
from continuous_learning.core.workspace import WORKSPACE_FILE
from continuous_learning.ml.core.kept_phase import LastProgress, keep, kept, kept_path, report_kept
from continuous_learning.ml.core.protocol import (
    CANCEL_FILE,
    DONE,
    ERROR,
    HEARTBEAT,
    HELLO,
    PROGRESS,
    PROTOCOL_VERSION,
    STOP_FILE,
    WARNING,
    Message,
    ProtocolError,
    parse_line,
)
from continuous_learning.paths import WORKERS_DIR

LOGGER = logging.getLogger(__name__)

RUN_SCRIPT = WORKERS_DIR / "run.py"
SPEC_FILE = "spec.json"
CACHE_VARIABLES: dict[str, tuple[str, ...]] = {
    "TORCH_HOME": ("cache", "torch"),
    "HF_HOME": ("cache", "hf"),
    "HF_HUB_CACHE": ("cache", "hf", "hub"),
}
# transformers 5 fetches compiled layers from the Hub ("hub kernels") when it loads a network and again at
# each switch between training and inference: code downloaded without the consent the app asks for every
# download, and one call to the Hub per step of a training (the Hub then answers 429 and the training fails)
FIXED_VARIABLES = {"PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1", "USE_HUB_KERNELS": "NO"}
WORKER_ERROR = "worker_error"
LOG_FILE = "worker.log"
STDERR_LINES = 20  # lines of the log kept in ``worker_crashed``
KILL_TIMEOUT = 5.0  # seconds to wait for terminated processes before killing them
SECRET = re.compile(r"hf_[A-Za-z0-9]+")
OUT_OF_MEMORY = re.compile(r"\b(?:MemoryError|OutOfMemoryError)\b|out of memory", re.IGNORECASE)
# torch raises ``OutOfMemoryError`` only for a GPU; its message names the backend (CUDA, MPS, HIP, XPU)
GPU_OUT_OF_MEMORY = re.compile(
    r"\bOutOfMemoryError\b|\b(?:CUDA|MPS|HIP|XPU)\b[^\n]*out of memory", re.IGNORECASE
)
# Windows: no console window for the worker when the server runs without one.
CREATION_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0


class Context(Protocol):
    """What the runner reports to: the ``JobContext`` of the scheduler fits."""

    def progress(
        self, done: int, total: int, unit: str = UNIT_ITEMS, phase: str | None = None, kept: int = 0
    ) -> None:
        """Report the work done.

        Args:
            done: units done.
            total: units in all.
            unit: what the units count.
            phase: the step the worker is in.
            kept: units of ``done`` an earlier attempt of the job finished (only passed when there are some).
        """

    def cancelled(self) -> bool:
        """Tell whether the job must stop.

        Returns:
            True after a cancel request.
        """


@dataclass(frozen=True)
class Limits:
    """Times of the watchdog, in seconds.

    Attributes:
        heartbeat: the longest silence allowed (any line counts, ``heartbeat`` included).
        beat: the seconds between two ``heartbeat`` lines the worker is asked to write (0 asks for none); well
            under ``heartbeat``.
        stall: the longest time allowed with only ``heartbeat`` lines (no progress, log or other line).
        cancel_grace: how long a worker has to end after ``cancel`` before its tree is stopped.
        exit_grace: how long a worker has to exit after its final line.
        poll: how often the loop checks the clock and the cancel flag.
        max_seconds: the longest a worker may run, 0 for no limit.
        clock: the monotonic clock of the watchdog in seconds; tests replace it to take real time out.
    """

    heartbeat: float = 120.0
    beat: float = 30.0
    stall: float = 3600.0
    cancel_grace: float = 5.0
    exit_grace: float = 10.0
    poll: float = 0.1
    max_seconds: float = 0.0
    clock: Callable[[], float] = time.monotonic


@dataclass
class Outcome:
    """How a worker ended when it did not fail.

    Attributes:
        result: the ``result`` of ``done`` (empty when a cancelled worker had to be stopped).
        cancelled: the worker stopped early because of a cancel.
        hello: the fields of the ``hello`` line (python, pid, device...), empty if none came.
        warnings: the fields of each ``warning`` line and non-fatal ``error`` line.
    """

    result: JsonObject
    cancelled: bool
    hello: JsonObject = field(default_factory=dict)
    warnings: list[JsonObject] = field(default_factory=list)


def mask_secrets(text: str) -> str:
    """Hide tokens in text that may reach the interface.

    Args:
        text: log text.

    Returns:
        The text with every ``hf_...`` token replaced by ``hf_***``.
    """
    return SECRET.sub("hf_***", text)


def log_tail(path: Path, lines: int = STDERR_LINES) -> str:
    """Read the end of a worker log, secrets masked.

    Args:
        path: the log file.
        lines: how many lines to keep.

    Returns:
        The last lines joined by newlines; empty when the file cannot be read.
    """
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    return mask_secrets("\n".join(text.splitlines()[-lines:]))


def kill_tree(pid: int, timeout: float = KILL_TIMEOUT) -> None:
    """Stop a process and all its descendants: terminate, wait, then kill what is left.

    Args:
        pid: the root process.
        timeout: seconds to wait after terminating.
    """
    try:
        root = psutil.Process(pid)
        processes = [*root.children(recursive=True), root]
    except psutil.NoSuchProcess:
        return
    for process in processes:
        try:
            process.terminate()
        except psutil.NoSuchProcess:
            continue
    _, alive = psutil.wait_procs(processes, timeout=timeout)
    for process in alive:
        try:
            process.kill()
        except psutil.NoSuchProcess:
            continue


def pump(stream: IO[bytes], lines: "queue.Queue[bytes | None]") -> None:
    """Copy the lines of a stream into a queue, then ``None`` at the end (the reader thread).

    Args:
        stream: the stdout of the worker.
        lines: the queue the main loop reads.
    """
    try:
        for raw in iter(stream.readline, b""):
            lines.put(raw)
    except (OSError, ValueError):  # the pipe was closed under the reader
        pass
    finally:
        lines.put(None)


def out_of_memory(*texts: str) -> WorkerOutOfMemory | None:
    """Tell whether an exception name or a log says the worker ran out of memory, and of which memory.

    Args:
        texts: exception names, messages or log lines.

    Returns:
        The error for ``MemoryError``, ``OutOfMemoryError`` or a text that says "out of memory" (of the GPU
        when the text names it), else None.
    """
    if not any(OUT_OF_MEMORY.search(text) for text in texts):
        return None
    return WorkerOutOfMemory(gpu=any(GPU_OUT_OF_MEMORY.search(text) for text in texts))


def failure(message: Message) -> AppError:
    """Turn a fatal ``error`` line into the error of the job.

    Args:
        message: the line.

    Returns:
        The ``AppError`` of its code when the code is registered, else ``worker_error`` (also for a
        ``worker_error`` line, whose ``params.error`` names the exception).
    """
    code = str(message.fields["code"])
    memory = out_of_memory(str(message.fields["params"].get("error", "")), str(message.fields["message"]))
    if code == WORKER_ERROR and memory is not None:
        return memory
    if code in ERROR_CODES and code != WORKER_ERROR:
        return AppError(code, dict(message.fields["params"]))
    if code == WORKER_ERROR:
        code = str(message.fields["params"].get("error", code))
    return WorkerError(code, mask_secrets(str(message.fields["message"])))


def write_spec(run_dir: Path, spec: JsonObject) -> Path:
    """Write the spec of a run.

    Args:
        run_dir: the run folder (created if needed).
        spec: the spec.

    Returns:
        The path of ``spec.json``.
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / SPEC_FILE
    path.write_text(json.dumps(spec, ensure_ascii=False, indent=1), encoding="utf-8")
    return path


def workspace_of(folder: Path) -> Path | None:
    """Find the workspace a run folder is in.

    Args:
        folder: the run folder (``<home>/runs/<job id>``).

    Returns:
        The nearest folder up the tree that holds ``workspace.json``, or None.
    """
    for place in (folder, *folder.parents):
        if (place / WORKSPACE_FILE).is_file():
            return place
    return None


def default_limits(run_dir: Path) -> Limits:
    """Give the watchdog times of a run: the defaults, with the time limit of the settings of its workspace.

    Args:
        run_dir: the run folder.

    Returns:
        The limits (no time limit outside a workspace).
    """
    workspace = workspace_of(run_dir)
    return Limits(max_seconds=0.0 if workspace is None else job_max_seconds(workspace))


def worker_caches(root: Path) -> dict[str, str]:
    """Give the cache variables of a worker, under the home of the application.

    Args:
        root: the home of the application.

    Returns:
        ``TORCH_HOME``, ``HF_HOME`` and ``HF_HUB_CACHE`` set to folders under ``<home>/cache/``, so a library
        that downloads on its own never writes to the global caches of the person.
    """
    return {name: str(root.joinpath(*parts)) for name, parts in CACHE_VARIABLES.items()}


def worker_environment(run_dir: Path | None = None) -> dict[str, str]:
    """Give the environment of a worker: the server's, with UTF-8 output, no hub kernels and the app's caches.

    Args:
        run_dir: the run folder; when it is inside a workspace the caches go under its ``cache`` folder.

    Returns:
        The variables; ``FIXED_VARIABLES`` win over the server's.
    """
    root = None if run_dir is None else workspace_of(run_dir)
    caches = {} if root is None else worker_caches(root)
    return {**os.environ, **FIXED_VARIABLES, **caches}


class _Run:
    """The state of one worker while it runs (``run_worker`` drives it).

    Args:
        process: the worker process.
        context: where progress goes and the cancel comes from.
        limits: the watchdog times.
        on_message: called with every valid line, or None.
        cancel_file: the file that asks the worker to stop.
    """

    def __init__(
        self,
        process: "subprocess.Popen[bytes]",
        context: Context,
        limits: Limits,
        on_message: Callable[[Message], None] | None,
        cancel_file: Path,
    ) -> None:
        self.process = process
        self.cancel_file = cancel_file
        self.context = context
        self.limits = limits
        self.on_message = on_message
        self.lines: queue.Queue[bytes | None] = queue.Queue()
        self.hello: JsonObject = {}
        self.warnings: list[JsonObject] = []
        self.result: JsonObject | None = None
        self.fatal: Message | None = None
        self.cancel_sent_at: float | None = None

    def follow(self) -> bool:
        """Read lines until the final line, the end of the output, a silence, a stall or a late cancel.

        Returns:
            True when the worker had to be stopped after a cancel; False otherwise.

        Raises:
            WorkerTimeout: on a silence longer than the heartbeat.
            WorkerStalled: on heartbeats alone for longer than the stall limit.
            WorkerTimeLimit: when the worker runs longer than ``Limits.max_seconds``.
            WorkerProtocol: on a malformed line.
            WorkerProtocolMismatch: when ``hello`` names another protocol version.
        """
        last_line = last_activity = before = started = self.limits.clock()
        while True:
            try:
                raw = self.lines.get(timeout=self.limits.poll)
            except queue.Empty:
                raw = b""
            else:
                if raw is None:
                    return False
                last_line = self.limits.clock()
            if raw.strip():
                if self.handle(raw).type != HEARTBEAT:
                    last_activity = last_line
                if self.result is not None or self.fatal is not None:
                    return False
            now = self.limits.clock()
            gap = now - before
            if gap > self.limits.heartbeat:
                # the watchdog itself did not run (the computer slept): that time is no one's silence
                last_line, last_activity = min(now, last_line + gap), min(now, last_activity + gap)
            before = now
            if self.cancel_sent_at is None and self.context.cancelled():
                self.send_cancel()
                self.cancel_sent_at = now
            if self.cancel_sent_at is not None and now - self.cancel_sent_at > self.limits.cancel_grace:
                return True
            if self.limits.max_seconds and now - started > self.limits.max_seconds:
                raise WorkerTimeLimit(self.limits.max_seconds)
            if now - last_line > self.limits.heartbeat:
                raise WorkerTimeout(self.limits.heartbeat)
            if now - last_activity > self.limits.stall:
                raise WorkerStalled(self.limits.stall)

    def handle(self, raw: bytes) -> Message:
        """Validate one line and act on it.

        Args:
            raw: the line.

        Returns:
            The message of the line.

        Raises:
            WorkerProtocol: if the line is malformed or the first line is not ``hello``.
            WorkerProtocolMismatch: if ``hello`` names another protocol version.
        """
        try:
            message = parse_line(raw)
        except ProtocolError as error:
            raise WorkerProtocol(error.reason) from error
        if not self.hello and message.type not in (HELLO, ERROR, HEARTBEAT):
            raise WorkerProtocol(f"first line is {message.type}, expected hello")
        if message.type == HELLO:
            if message.fields["protocol"] != PROTOCOL_VERSION:
                raise WorkerProtocolMismatch(message.fields["protocol"], PROTOCOL_VERSION)
            self.hello = dict(message.fields)
        elif message.type == PROGRESS:
            kept = message.fields.get("kept")
            extra: dict[str, int] = {}  # a context that never resumes need not know about kept
            if isinstance(kept, int) and not isinstance(kept, bool) and kept > 0:
                extra["kept"] = kept
            self.context.progress(
                int(message.fields["done"]),
                int(message.fields["total"]),
                str(message.fields.get("unit") or UNIT_ITEMS),
                str(message.fields["phase"]),
                **extra,
            )
        elif message.type == WARNING or (message.type == ERROR and not message.fields["fatal"]):
            self.warnings.append(dict(message.fields))
        elif message.type == ERROR:
            self.fatal = message
        elif message.type == DONE:
            self.result = dict(message.fields["result"])
        if self.on_message is not None:
            self.on_message(message)
        return message

    def send_cancel(self) -> None:
        """Create the cancel file the worker checks; a failure only shortens the wait to the grace time."""
        try:
            self.cancel_file.touch()
        except OSError:
            LOGGER.warning("could not create %s", self.cancel_file)

    def wait_exit(self) -> int | None:
        """Wait for the process to exit after its final line, stopping it if it lingers.

        Returns:
            The exit code (None when it had to be killed and gave none).
        """
        try:
            return self.process.wait(self.limits.exit_grace)
        except subprocess.TimeoutExpired:
            kill_tree(self.process.pid)
            return self.process.poll()


def run_worker(
    python: Path,
    spec: JsonObject,
    run_dir: Path,
    context: Context,
    limits: Limits | None = None,
    on_message: Callable[[Message], None] | None = None,
) -> Outcome:
    """Run one operation in a worker subprocess and wait for its end.

    Args:
        python: the ML Python that runs the worker.
        spec: the spec (``protocol``, ``job``, ``op``, ``family``, ``worker``, ``device``, ``params``...).
        run_dir: the run folder (keep it short: Windows paths are limited); ``spec.json``, ``worker.log``
            (stderr) and the cancel file go there.
        context: where progress goes and the cancel comes from.
        limits: the watchdog times; None uses the defaults, with the time limit of the workspace settings.
        on_message: called with every valid line (the tests and the log use it).

    Returns:
        How the worker ended.

    Raises:
        AppError: the error the worker reported (its own code, or ``worker_error``).
        WorkerTimeout: the worker was silent too long; its process tree was stopped.
        WorkerStalled: the worker sent only heartbeats too long; its process tree was stopped.
        WorkerTimeLimit: the worker ran longer than the limit; its process tree was stopped.
        WorkerOutOfMemory: the worker ran out of memory.
        WorkerProtocol: a malformed line; the worker was stopped.
        WorkerProtocolMismatch: the worker speaks another protocol version.
        WorkerCrashed: the process ended without a final line, or could not be started.
    """
    keeping = kept_path(run_dir, spec)
    earlier = None if keeping is None else kept(keeping, spec)
    if earlier is not None:  # an earlier attempt of the job ended this operation: its answer stands
        report_kept(context, earlier["progress"])
        return Outcome(earlier["result"], cancelled=False)
    watch = LastProgress(on_message)
    limits = limits or default_limits(run_dir)
    cancel_file = run_dir / CANCEL_FILE
    cancel_file.unlink(missing_ok=True)  # left by an earlier attempt the app stopped: this one resumes
    stop_file = run_dir / STOP_FILE
    stop_file.unlink(missing_ok=True)
    spec_path = write_spec(
        run_dir,
        {
            **spec,
            "cancel_file": str(cancel_file),
            "stop_file": str(stop_file),
            "heartbeat_interval": limits.beat,
        },
    )
    log_path = run_dir / LOG_FILE
    announce(context, LOAD)  # the worker says nothing while it starts and loads its model
    with log_path.open("wb") as log:
        try:
            process = subprocess.Popen(
                [str(python), "-u", str(RUN_SCRIPT), str(spec_path)],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=log,
                cwd=run_dir,
                env=worker_environment(run_dir),
                creationflags=CREATION_FLAGS,
            )
        except OSError as error:
            raise WorkerCrashed(None, mask_secrets(str(error))) from error
        run = _Run(process, context, limits, watch, cancel_file)
        assert process.stdout is not None
        reader = threading.Thread(
            target=pump, args=(process.stdout, run.lines), name="worker-stdout", daemon=True
        )
        reader.start()
        try:
            stopped = run.follow()
        except BaseException:  # watchdog, malformed line, or the server itself stopping: no orphan left
            kill_tree(process.pid)
            process.wait()
            _close(process)
            raise
        if stopped:
            kill_tree(process.pid)
            exit_code: int | None = process.wait()
        else:
            exit_code = run.wait_exit()
        _close(process)
        reader.join(limits.exit_grace)
    outcome = _outcome(run, exit_code, log_path)
    if keeping is not None and not outcome.cancelled and not context.cancelled():
        keep(keeping, spec, outcome.result, watch.last)
    return outcome


def _close(process: "subprocess.Popen[bytes]") -> None:
    """Close the pipes of a finished worker.

    Args:
        process: the process.
    """
    for stream in (process.stdout,):
        if stream is not None:
            try:
                stream.close()
            except OSError:
                continue


def _outcome(run: _Run, exit_code: int | None, log_path: Path) -> Outcome:
    """Decide how a run ended once its process is gone.

    Args:
        run: the state of the run.
        exit_code: the exit code of the process.
        log_path: its stderr log.

    Returns:
        The outcome of a run that did not fail.

    Raises:
        AppError: the fatal error the worker reported.
        WorkerOutOfMemory: no final line came and the last log lines say the memory ran out.
        WorkerCrashed: no final line came and no cancel explains it.
    """
    if run.fatal is not None:
        raise failure(run.fatal)
    if run.result is not None:
        return Outcome(run.result, bool(run.result.get("cancelled")), run.hello, run.warnings)
    if run.cancel_sent_at is not None:
        return Outcome({}, True, run.hello, run.warnings)
    tail = log_tail(log_path)
    memory = out_of_memory(tail)
    if memory is not None:
        raise memory
    raise WorkerCrashed(exit_code, tail)
