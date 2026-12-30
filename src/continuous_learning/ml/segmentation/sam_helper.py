"""The warm workers of click-to-segment: SAM 2.1 kept loaded while the annotation view is open.

The image encoder is heavy and runs as an ``ml_sam_encode`` job on the lane of its device
(``ml/segmentation/sam.py``), so one heavy job per device still holds. The job sends its images to the warm
encoder (``SamHelpers.encode``), so the network loads once for the images opened one after the other
instead of once per image. Each click only runs the prompt encoder and the mask decoder on the cached
embedding: that is light, and it must answer at once, so it does not queue and has its own warm decoder,
never waiting behind an image being encoded. On the processor the two share the threads
(``helper_threads``), so a click does not fight the encoder of the next image for the cores. A worker of
the ``sam21`` component starts in ``serve`` mode (``<ml_python> run.py spec.json``, stdin kept open) when
it is first needed; each click or image is one request line on its stdin and one ``reply`` line on its
stdout (``workers/sam.py``). The masks travel as PNG files in the run folder, read back and removed at once.

The decoder starts loading as soon as the view gets an image ready (``warm``), in the background and next to
the encoder, so the first click does not wait for a network to load.

The worker stops when the view closes (``close``), when it has been idle for ``IDLE_SECONDS`` (``reap``, run
by a timer thread, so a tab closed without saying so leaves nothing behind), and when the server stops. A
worker that dies or answers nothing is stopped with its process tree; the next click starts a new one.
"""

import base64
import json
import queue
import shutil
import subprocess
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any

import numpy as np
from PIL import Image

from continuous_learning.core.errors import AppError
from continuous_learning.core.errors_ml import SamDecodeFailed, WorkerCrashed, WorkerProtocol, WorkerTimeout
from continuous_learning.core.process_tree import kill_tree
from continuous_learning.core.storage import JsonObject
from continuous_learning.ml.core.protocol import ERROR, HELLO, PROGRESS, REPLY, ProtocolError, parse_line
from continuous_learning.ml.core.runner import (
    CREATION_FLAGS,
    LOG_FILE,
    RUN_SCRIPT,
    Context,
    failure,
    log_tail,
    mask_secrets,
    pump,
    worker_environment,
    write_spec,
)
from continuous_learning.ml.segmentation.sam import SamChoice, build_spec

SERVE = "serve"
HELPER_JOB = "sam-helper"
IDLE_SECONDS = 600.0  # a worker unused this long is stopped
START_SECONDS = 300.0  # the longest wait for the network to load
REPLY_SECONDS = 60.0  # the longest wait for one answer
ENCODE_SECONDS = 600.0  # the longest wait for the embedding of one image
DECODER = "decoder"  # the warm worker of the clicks
ENCODER = "encoder"  # the warm worker of the images to encode
PHASE_ENCODE = "encode"
REAP_EVERY = 30.0  # seconds between two looks for idle workers
STOP_GRACE = 5.0  # seconds a worker has to end after ``stop`` before its tree is stopped
MULTIMASK_PROMPTS = 2  # up to this many prompts the decoder gives three candidates, then one
DECODER_THREADS = 2  # the light decoder on the processor; the encoder of the next image keeps the rest


@dataclass(frozen=True)
class Candidate:
    """One mask the decoder proposes.

    Attributes:
        png: the mask, a PNG at the size of the image (255 inside, 0 outside).
        area: the share of the image it covers, 0 to 1.
        iou: the IoU the network predicts for it, or None when it gave none.
    """

    png: bytes
    area: float
    iou: float | None

    def to_json(self) -> JsonObject:
        """Give the candidate as the API sends it.

        Returns:
            ``{png (base64), area, iou_pred}``.
        """
        return {
            "png": base64.b64encode(self.png).decode("ascii"),
            "area": round(self.area, 6),
            "iou_pred": self.iou,
        }


def multimask_for(prompt: Mapping[str, Any]) -> bool:
    """Tell whether a prompt asks for three candidates: while it holds one or two prompts (points or a box).

    Args:
        prompt: ``{points, box}``.

    Returns:
        True for one or two prompts.
    """
    count = len(prompt.get("points") or []) + (1 if prompt.get("box") else 0)
    return count <= MULTIMASK_PROMPTS


def read_candidates(folder: Path, names: list[str], scores: list[Any]) -> list[Candidate]:
    """Read the masks a reply names, smallest first.

    Args:
        folder: where the worker wrote them.
        names: their file names.
        scores: their predicted IoU, in the same order (may be shorter or empty).

    Returns:
        The candidates, ordered by area (small to large); ``iou`` is None for a mask without a score.
    """
    found: list[Candidate] = []
    for number, name in enumerate(names):
        data = (folder / name).read_bytes()
        with Image.open(folder / name) as picture:
            pixels = np.asarray(picture.convert("L")) > 0
        score = scores[number] if number < len(scores) else None
        iou = float(score) if isinstance(score, (int, float)) and not isinstance(score, bool) else None
        found.append(Candidate(data, float(pixels.mean()) if pixels.size else 0.0, iou))
    return sorted(found, key=lambda item: item.area)


def best_index(candidates: list[Candidate]) -> int | None:
    """Find the candidate the network thinks best (the "Best guess" of the screen).

    Args:
        candidates: the candidates.

    Returns:
        The index of the highest predicted IoU, or None when a candidate has none (no marker is drawn then).
    """
    if not candidates or any(item.iou is None for item in candidates):
        return None
    return max(range(len(candidates)), key=lambda index: candidates[index].iou or 0.0)


class SamHelper:
    """One warm worker of the ``sam21`` component.

    Args:
        python: the ML Python.
        folder: its run folder (``spec.json``, ``worker.log`` and the masks of each reply).
        spec: the spec of the ``serve`` operation.
        clock: the monotonic clock in seconds.
    """

    def __init__(
        self, python: Path, folder: Path, spec: JsonObject, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self.python = python
        self.folder = folder
        self.spec = spec
        self.clock = clock
        self.lock = threading.Lock()
        self.lines: queue.Queue[bytes | None] = queue.Queue()
        self.process: subprocess.Popen[bytes] | None = None
        self.log: IO[bytes] | None = None
        self.number = 0
        self.used = clock()
        self.load_seconds = 0.0
        self.begun = False  # ``warm`` started it (or tried to)
        self.closed = False  # ``stop`` ran: a start still loading is stopped when it ends

    def warm(self, timeout: float = START_SECONDS) -> None:
        """Start the worker unless it was started already; a caller that comes while it loads waits for it.

        Args:
            timeout: the longest wait for the network to load, seconds.

        Raises:
            WorkerCrashed: if it cannot start, ends while loading, or was stopped meanwhile.
            WorkerTimeout: if it does not get ready in time.
            AppError: the error the worker reported while loading.
        """
        with self.lock:
            if self.begun:
                return
            self.begun = True
            if self.closed:
                raise WorkerCrashed(None, "stopped")
            self.start(timeout)
            if self.closed:  # stopped while it loaded (the view closed, the server stops)
                self.stop()
                raise WorkerCrashed(None, "stopped")

    def alive(self) -> bool:
        """Tell whether the worker process runs.

        Returns:
            True while it runs.
        """
        return self.process is not None and self.process.poll() is None

    def start(self, timeout: float = START_SECONDS) -> None:
        """Start the worker and wait until the network is loaded.

        Args:
            timeout: the longest wait, seconds.

        Raises:
            WorkerCrashed: if it cannot start or ends while loading.
            WorkerTimeout: if it does not get ready in time.
            AppError: the error the worker reported while loading.
        """
        spec_path = write_spec(self.folder, self.spec)
        self.log = (self.folder / LOG_FILE).open("wb")
        try:
            self.process = subprocess.Popen(
                [str(self.python), "-u", str(RUN_SCRIPT), str(spec_path)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self.log,
                cwd=self.folder,
                env=worker_environment(self.folder),
                creationflags=CREATION_FLAGS,
            )
        except OSError as error:
            self.log.close()
            raise WorkerCrashed(None, mask_secrets(str(error))) from error
        assert self.process.stdout is not None
        threading.Thread(target=pump, args=(self.process.stdout, self.lines), daemon=True).start()
        hello = False
        started = time.monotonic()
        deadline = self.clock() + timeout
        while True:
            message = self._next(deadline, timeout)
            if message.type == HELLO:
                hello = True
            elif message.type == ERROR and message.fields["fatal"]:
                self.stop()
                raise failure(message)
            elif hello and message.type == PROGRESS:  # the first progress line: the network is loaded
                self.used = self.clock()
                self.load_seconds = time.monotonic() - started
                return

    def _next(self, deadline: float, timeout: float) -> Any:
        """Wait for the next valid line.

        Args:
            deadline: the clock value at which to give up.
            timeout: the wait the deadline came from (for the error).

        Returns:
            The message.

        Raises:
            WorkerTimeout: past the deadline (the worker is stopped).
            WorkerCrashed: if the worker ended (it is stopped).
            WorkerProtocol: on a malformed line (it is stopped).
        """
        while True:
            left = deadline - self.clock()
            try:
                raw = self.lines.get(timeout=max(0.0, left)) if left > 0 else self.lines.get_nowait()
            except queue.Empty:
                self.stop()
                raise WorkerTimeout(int(timeout)) from None
            if raw is None:
                code = self.process.poll() if self.process else None
                self.stop()
                raise WorkerCrashed(code, log_tail(self.folder / LOG_FILE))
            try:
                return parse_line(raw)
            except ProtocolError as error:
                self.stop()
                raise WorkerProtocol(error.reason) from error

    def decode(
        self, embedding: Path, prompt: Mapping[str, Any], multimask: bool, timeout: float = REPLY_SECONDS
    ) -> list[Candidate]:
        """Decode one prompt on a cached embedding.

        Args:
            embedding: the embedding file of the image.
            prompt: ``{points: [[x, y, label]], box: [x0, y0, x1, y1]}`` in pixels of the image.
            multimask: three candidates instead of one.
            timeout: the longest wait for the answer, seconds.

        Returns:
            The candidates, smallest first.

        Raises:
            SamDecodeFailed: if the worker could not decode this request.
            WorkerTimeout: if it did not answer in time (it is stopped).
            WorkerCrashed: if it ended (it is stopped).
        """
        with self.lock:
            out = self.folder / f"r{self.number + 1}"
            request = {
                "op": "decode",
                "embedding": str(embedding),
                "out_dir": str(out),
                "prompt": dict(prompt),
                "multimask": multimask,
            }
            result = self._exchange(request, timeout)
            try:
                if "error" in result:
                    raise SamDecodeFailed(str(result["error"]))
                return read_candidates(out, list(result.get("masks", [])), list(result.get("iou", [])))
            finally:
                shutil.rmtree(out, ignore_errors=True)

    def encode(self, image: Path, out: Path, precision: str, timeout: float = ENCODE_SECONDS) -> JsonObject:
        """Encode one image into its embedding file.

        Args:
            image: the image file.
            out: the embedding file to write.
            precision: ``f32`` or ``f16``.
            timeout: the longest wait for the answer, seconds.

        Returns:
            ``{bytes, seconds}``, or ``{error: bad_image, message}`` when the image cannot be read.

        Raises:
            WorkerTimeout: if it did not answer in time (it is stopped).
            WorkerCrashed: if it ended (it is stopped).
        """
        with self.lock:
            request = {"op": "encode", "path": str(image), "out": str(out), "precision": precision}
            return self._exchange(request, timeout)

    def _exchange(self, request: JsonObject, timeout: float) -> JsonObject:
        """Send one request and wait for its reply (called with ``lock`` held).

        Args:
            request: the request without its number.
            timeout: the longest wait for the answer, seconds.

        Returns:
            The ``result`` of the reply.

        Raises:
            WorkerTimeout: if it did not answer in time (it is stopped).
            WorkerCrashed: if it ended (it is stopped).
            AppError: the fatal error the worker reported.
        """
        self.number += 1
        line = {"request": self.number, **request}
        try:
            assert self.process is not None and self.process.stdin is not None
            self.process.stdin.write((json.dumps(line) + "\n").encode("utf-8"))
            self.process.stdin.flush()
        except (OSError, ValueError, AssertionError) as error:
            self.stop()
            raise WorkerCrashed(None, mask_secrets(str(error))) from error
        deadline = self.clock() + timeout
        while True:
            message = self._next(deadline, timeout)
            if message.type == REPLY and message.fields["request"] == self.number:
                break
            if message.type == ERROR and message.fields["fatal"]:
                self.stop()
                raise failure(message)
        self.used = self.clock()
        return dict(message.fields["result"])

    def idle(self) -> float:
        """Tell how long the worker has waited since its last answer.

        Returns:
            Seconds.
        """
        return self.clock() - self.used

    def ask_stop(self) -> None:
        """Ask the worker to end without waiting (a ``stop`` line, then its stdin closes); ``stop`` waits."""
        process = self.process
        if process is None or process.poll() is not None:
            return
        stdin = process.stdin
        if stdin is None or stdin.closed:
            return
        try:
            stdin.write(b'{"op": "stop"}\n')
            stdin.close()
        except (OSError, ValueError):
            kill_tree(process.pid)

    def stop(self, deadline: float | None = None) -> None:
        """Ask the worker to end, then stop its process tree if it does not; remove the run folder.

        Args:
            deadline: the ``time.monotonic()`` value by which it must have ended; None gives it
                ``STOP_GRACE`` seconds from now.
        """
        process = self.process
        if process is not None and process.poll() is None:
            self.ask_stop()
            end = time.monotonic() + STOP_GRACE if deadline is None else deadline
            try:
                process.wait(max(0.0, end - time.monotonic()))
            except subprocess.TimeoutExpired:
                kill_tree(process.pid)
                process.wait()
        if process is not None:
            for stream in (process.stdin, process.stdout):
                if stream is not None and not stream.closed:
                    stream.close()
        if self.log is not None and not self.log.closed:
            self.log.close()
        self.process = None
        self.closed = True
        shutil.rmtree(self.folder, ignore_errors=True)


def helper_threads(threads: int, role: str) -> int:
    """Share the threads of the processor between the warm decoder and encoder, which run side by side.

    Args:
        threads: the threads a worker on the processor gets (``cpu_threads``), 0 on another device.
        role: ``decoder`` or ``encoder``.

    Returns:
        ``DECODER_THREADS`` for the decoder and the rest for the encoder (at least 1 each); 0 stays 0.
    """
    if threads == 0:
        return 0
    if role == DECODER:
        return min(DECODER_THREADS, threads)
    return max(1, threads - DECODER_THREADS)


class SamHelpers:
    """The warm workers of the server, at most one decoder and one encoder per component, variant and device.

    Args:
        root: the workspace (the run folders go under ``runs/``).
        idle: seconds after which an unused worker is stopped.
        clock: the monotonic clock in seconds.
        test: knobs only the tests set (``{"fake": true}`` swaps the network).
    """

    def __init__(
        self,
        root: Path,
        idle: float = IDLE_SECONDS,
        clock: Callable[[], float] = time.monotonic,
        test: Mapping[str, Any] | None = None,
    ) -> None:
        self.root = root
        self.idle = idle
        self.clock = clock
        self.test = dict(test) if test else None
        self.lock = threading.Lock()
        self.helpers: dict[tuple[str, str, str, str, str], SamHelper] = {}
        self.stopping = threading.Event()
        self.reaper: threading.Thread | None = None

    def helper(
        self, python: Path, choice: SamChoice, device: str, weights: Path | None, role: str = DECODER
    ) -> SamHelper:
        """Give the running worker of a choice, starting it when there is none.

        Args:
            python: the ML Python.
            choice: the component, variant and precision.
            device: the device id.
            weights: the cached weights file.
            role: ``decoder`` (the clicks) or ``encoder`` (the images).

        Returns:
            The worker, loaded. The load runs outside the lock of the workers, so the decoder and the encoder
            load side by side; a second caller of the same worker waits for its load.

        Raises:
            WorkerCrashed: if it cannot start.
            WorkerTimeout: if it does not get ready in time.
        """
        key = (str(python), choice.component.id, choice.variant.id, device, role)
        with self.lock:
            found = self.helpers.get(key)
            if found is None or (found.begun and not found.alive() and not found.lock.locked()):
                if found is not None:
                    found.stop()
                if self.stopping.is_set():
                    raise WorkerCrashed(None, "stopped")
                tag = f"{HELPER_JOB}-{role}-{choice.variant.id}-{device.replace(':', '')}"
                shutil.rmtree(self.root / "runs" / tag, ignore_errors=True)
                spec = build_spec(HELPER_JOB, choice, device, weights, [], self.test)
                spec["op"] = SERVE
                spec["threads"] = helper_threads(spec["threads"], role)
                found = SamHelper(python, self.root / "runs" / tag, spec, self.clock)
                self.helpers[key] = found
                self._watch()
        found.warm()
        return found

    def warm(self, python: Path, choice: SamChoice, device: str, weights: Path | None) -> bool:
        """Start loading the decoder of a choice in the background, when it is not running or loading yet.

        A failure is left for the first click, which starts it again and reports the error.

        Args:
            python: the ML Python.
            choice: the component, variant and precision.
            device: the device id.
            weights: the cached weights file.

        Returns:
            True when a load began, False when the decoder runs or loads already, or the server stops.
        """
        key = (str(python), choice.component.id, choice.variant.id, device, DECODER)
        with self.lock:
            found = self.helpers.get(key)
            if self.stopping.is_set() or (found is not None and (found.alive() or found.lock.locked())):
                return False
        thread = threading.Thread(
            target=self._warm, args=(python, choice, device, weights), name="sam-helper-warm", daemon=True
        )
        thread.start()
        return True

    def _warm(self, python: Path, choice: SamChoice, device: str, weights: Path | None) -> None:
        """Load the decoder of a choice (the thread of ``warm``); an error is left for the first click.

        Args:
            python: the ML Python.
            choice: the component, variant and precision.
            device: the device id.
            weights: the cached weights file.
        """
        try:
            self.helper(python, choice, device, weights)
        except AppError:
            return

    def decode(
        self,
        python: Path,
        choice: SamChoice,
        device: str,
        weights: Path | None,
        embedding: Path,
        prompt: Mapping[str, Any],
        multimask: bool | None = None,
    ) -> list[Candidate]:
        """Decode a prompt in the warm worker of a choice.

        Args:
            python: the ML Python.
            choice: the component, variant and precision.
            device: the device id.
            weights: the cached weights file.
            embedding: the embedding file of the image.
            prompt: ``{points, box}`` in pixels of the image.
            multimask: three candidates; None decides by the number of prompts (``multimask_for``).

        Returns:
            The candidates, smallest first.

        Raises:
            SamDecodeFailed: if the worker could not decode this request.
            WorkerCrashed: if the worker cannot start or ended.
            WorkerTimeout: if it did not answer in time.
        """
        self.reap()
        helper = self.helper(python, choice, device, weights)
        wanted = multimask_for(prompt) if multimask is None else multimask
        return helper.decode(embedding, prompt, wanted)

    def encode(
        self,
        python: Path,
        choice: SamChoice,
        device: str,
        weights: Path | None,
        todo: list[dict[str, str]],
        context: Context,
    ) -> JsonObject:
        """Encode images in the warm encoder of a choice, one request each, until done or cancelled.

        Args:
            python: the ML Python.
            choice: the component, variant and precision.
            device: the device id.
            weights: the cached weights file.
            todo: ``[{id, path, out}]`` in order.
            context: where progress goes and the cancel comes from (checked between two images).

        Returns:
            ``{encoded, skipped, cancelled, seconds, load_seconds, images_per_second}``; ``load_seconds`` is 0
            when the encoder was already loaded.

        Raises:
            WorkerCrashed: if the worker cannot start or ended (unless the job was cancelled meanwhile).
            WorkerTimeout: if it did not get ready or answer in time.
        """
        self.reap()
        helper = self.helper(python, choice, device, weights, ENCODER)
        load_seconds = helper.load_seconds if helper.number == 0 else 0.0
        encoded, skipped, cancelled = 0, [], False
        started = time.monotonic()
        context.progress(0, len(todo), phase=PHASE_ENCODE)
        for number, item in enumerate(todo):
            if context.cancelled():
                cancelled = True
                break
            try:
                answer = helper.encode(Path(item["path"]), Path(item["out"]), choice.precision)
            except (WorkerCrashed, WorkerTimeout):
                if not context.cancelled():  # the app stopping ends its workers: the job is cancelled
                    raise
                cancelled = True
                break
            if "error" in answer:
                skipped.append(item["id"])
            else:
                encoded += 1
            context.progress(number + 1, len(todo), phase=PHASE_ENCODE)
        seconds = time.monotonic() - started
        return {
            "encoded": encoded,
            "skipped": skipped,
            "cancelled": cancelled,
            "seconds": round(seconds, 3),
            "load_seconds": round(load_seconds, 3),
            "images_per_second": round(encoded / seconds, 3) if seconds > 0 and encoded else 0.0,
        }

    def running(self) -> int:
        """Count the workers running.

        Returns:
            How many are alive.
        """
        with self.lock:
            return sum(1 for helper in self.helpers.values() if helper.alive())

    def reap(self) -> int:
        """Stop the workers idle for longer than ``idle`` and forget the dead ones.

        Returns:
            How many were stopped or forgotten.
        """
        with self.lock:
            gone = [
                key
                for key, helper in self.helpers.items()
                if helper.begun
                and not helper.lock.locked()
                and (not helper.alive() or helper.idle() > self.idle)
            ]
            for key in gone:
                self.helpers.pop(key).stop()
            return len(gone)

    def close(self) -> int:
        """Stop every worker (the view closed, or the server stops).

        Returns:
            How many were running.
        """
        with self.lock:
            helpers = list(self.helpers.values())
            self.helpers.clear()
        count = sum(1 for helper in helpers if helper.alive())
        for helper in helpers:
            helper.stop()
        return count

    def shutdown(self, deadline: float | None = None) -> None:
        """Stop every worker and the timer thread: all are asked at once, then waited for together.

        Args:
            deadline: the ``time.monotonic()`` value by which every worker must have ended (the ones left are
                stopped with their tree); None gives them ``STOP_GRACE`` seconds from now.
        """
        self.stopping.set()
        with self.lock:
            helpers = list(self.helpers.values())
            self.helpers.clear()
        for helper in helpers:
            helper.ask_stop()
        end = time.monotonic() + STOP_GRACE if deadline is None else deadline
        for helper in helpers:
            helper.stop(end)

    def _watch(self) -> None:
        """Start the timer thread that stops the idle workers, once (called with the lock held)."""
        if self.reaper is None or not self.reaper.is_alive():
            self.reaper = threading.Thread(target=self._reap_loop, name="sam-helper-reaper", daemon=True)
            self.reaper.start()

    def _reap_loop(self) -> None:
        """Look for idle workers every ``REAP_EVERY`` seconds until the server stops."""
        while not self.stopping.wait(REAP_EVERY):
            self.reap()
