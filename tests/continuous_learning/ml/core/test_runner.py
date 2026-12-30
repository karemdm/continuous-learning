import json
import subprocess
import sys
import threading
import time
from functools import partial
from pathlib import Path

import psutil
import pytest

from continuous_learning.core.errors import AppError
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
from continuous_learning.ml.core import runner
from continuous_learning.ml.core.runner import Limits, kill_tree, log_tail, mask_secrets, run_worker

PYTHON = Path(sys.executable)
FAKE = runner.WORKERS_DIR / "fake.py"
# the real-time limits are far beyond what a healthy worker needs, even on a busy CPU: only a fake clock
# expires them
FAST = Limits(heartbeat=120.0, cancel_grace=60.0, exit_grace=60.0, poll=0.02)


class Context:
    """Records progress; ``cancel`` is set by the test."""

    def __init__(self):
        self.updates = []
        self.phases = []
        self.kept = []
        self.cancel = threading.Event()

    def progress(self, done, total, unit="items", phase=None, kept=0):
        self.updates.append((done, total))
        self.phases.append((phase, unit))
        self.kept.append(kept)

    def cancelled(self):
        return self.cancel.is_set()


class Clock:
    """A watchdog clock that only moves when the test says so, so a busy CPU cannot change the outcome.

    ``start`` makes it move ``step`` seconds on every reading instead (the watchdog reads it once per turn).
    """

    def __init__(self, step=0.0):
        self.now = 0.0
        self.step = step
        self.running = False

    def __call__(self):
        if self.running:
            self.now += self.step
        return self.now

    def advance(self, seconds):
        self.now += seconds

    def start(self):
        self.running = True


class Seen:
    """Records the pids a worker tells about and calls ``ready`` at its first line of the type ``trigger``."""

    def __init__(self, trigger, ready):
        self.trigger = trigger
        self.ready = ready
        self.pids = []
        self.fired = False

    def __call__(self, message):
        if message.type == "hello":
            self.pids.append(message.fields["pid"])
        if message.type == "log" and message.fields["message"].startswith("child "):
            self.pids.append(int(message.fields["message"].split()[1]))
        if message.type == self.trigger and not self.fired:
            self.fired = True
            self.ready()


def gone(pid):
    return not psutil.pid_exists(pid) or psutil.Process(pid).status() == psutil.STATUS_ZOMBIE


def spec(op="self_check", params=None, test=None, **extra):
    return {
        "protocol": 1,
        "job": "j0001",
        "op": op,
        "family": "fake-memory",
        "family_version": 1,
        "worker": str(FAKE),
        "device": "cpu",
        "threads": 1,
        "params": params or {},
        "test": test or {},
        **extra,
    }


def test_the_fake_self_check_runs_end_to_end(tmp_path):
    context = Context()
    messages = []
    outcome = run_worker(PYTHON, spec(), tmp_path / "run", context, FAST, messages.append)
    assert outcome.result["ok"] is True
    assert outcome.result["checks"] == ["shape", "norm", "determinism"]
    assert outcome.cancelled is False
    assert outcome.hello["family"] == "fake-memory"
    assert outcome.hello["device"] == "cpu"
    assert len(outcome.hello["worker_sha256"]) == 64
    assert context.updates[-1] == (10, 10)
    assert messages[0].type == "hello" and messages[-1].type == "done"
    assert (tmp_path / "run" / "spec.json").is_file()


def test_the_runner_forwards_the_phase_of_the_worker_with_the_unit_of_items(tmp_path):
    context = Context()
    run_worker(PYTHON, spec(), tmp_path / "run", context, FAST)
    assert context.phases[0] == ("load", "items")  # said before the worker starts and loads its model
    assert context.updates[0] == (0, 0)
    assert set(context.phases[1:]) == {("self_check", "items")}


def test_embed_writes_a_segment_skips_unreadable_files_and_counts_in_the_unit_of_the_worker(tmp_path):
    context = Context()
    image = tmp_path / "a.bin"
    image.write_bytes(b"pixels")
    images = [{"id": "a", "path": str(image)}, {"id": "gone", "path": str(tmp_path / "missing")}]
    out = tmp_path / "run" / "out"
    outcome = run_worker(
        PYTHON, spec("embed", inputs={"images": images}, out_dir=str(out)), tmp_path / "run", context, FAST
    )
    assert set(context.phases[1:]) == {("embed", "images")}
    assert outcome.result == {"embedded": 1, "skipped": ["gone"], "cancelled": False}
    assert outcome.warnings[0]["code"] == "bad_image"
    assert (out / "seg-000000.npy").is_file()


def test_cancel_asks_the_worker_which_stops_early(tmp_path):
    context = Context()
    started = threading.Event()

    def watch(message):
        if message.type == "progress":
            started.set()
            context.cancel.set()

    outcome = run_worker(PYTHON, spec(params={"delay_ms": 200}), tmp_path / "run", context, FAST, watch)
    assert started.is_set()
    assert outcome.cancelled is True
    assert outcome.result["steps"] < 10
    assert outcome.result["ok"] is False


def test_the_cancel_file_of_an_earlier_attempt_does_not_stop_the_worker_of_a_job_that_resumes(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "cancel").touch()  # left when the app stopped the first attempt
    outcome = run_worker(PYTHON, spec(), run, Context(), FAST)
    assert outcome.cancelled is False and outcome.result["ok"] is True


def test_cancel_stops_a_worker_that_does_not_listen(tmp_path):
    clock = Clock(step=0.5)  # once the worker is up, the grace ends after a few turns, far from the heartbeat
    limits = Limits(heartbeat=5.0, cancel_grace=1.0, exit_grace=60.0, poll=0.02, clock=clock)
    context = Context()
    context.cancel.set()
    seen = Seen("hello", clock.start)
    outcome = run_worker(
        PYTHON, spec(test={"hang_at": 0, "ignore_cancel": True}), tmp_path / "run", context, limits, seen
    )
    assert outcome.cancelled is True
    assert outcome.result == {}
    assert all(gone(pid) for pid in seen.pids) and len(seen.pids) == 1


def test_the_watchdog_stops_a_silent_worker_and_its_children(tmp_path):
    clock = Clock(step=0.25)  # turn by turn: a jump past the heartbeat would be a sleep of the computer
    limits = Limits(heartbeat=1.0, beat=0.0, cancel_grace=1.0, exit_grace=60.0, poll=0.02, clock=clock)
    # the worker has said all it will say once the child is told: let the silence pass
    seen = Seen("log", clock.start)
    with pytest.raises(WorkerTimeout) as caught:
        run_worker(
            PYTHON, spec(test={"hang_at": 0, "spawn_child": True}), tmp_path / "run", Context(), limits, seen
        )
    assert caught.value.code == "worker_timeout"
    assert len(seen.pids) == 2 and all(gone(pid) for pid in seen.pids)


class Beats:
    """Moves the watchdog clock ``seconds`` at every heartbeat line, as if each one came after a long wait."""

    def __init__(self, clock, seconds):
        self.clock = clock
        self.seconds = seconds
        self.count = 0

    def __call__(self, message):
        if message.type == "heartbeat":
            self.count += 1
            self.clock.advance(self.seconds)


def test_a_long_step_with_heartbeats_is_not_a_silence(tmp_path):
    clock = Clock()
    limits = Limits(
        heartbeat=1.0, beat=0.05, stall=1e6, cancel_grace=60.0, exit_grace=60.0, poll=0.02, clock=clock
    )
    beats = Beats(clock, limits.heartbeat * 0.9)
    test = {"slow_at": 3, "slow_seconds": 1.0}
    outcome = run_worker(PYTHON, spec(test=test), tmp_path / "run", Context(), limits, beats)
    assert outcome.result["ok"] is True
    assert beats.count * beats.seconds > limits.heartbeat  # far longer than the silence allowed


def test_a_worker_that_only_sends_heartbeats_is_stalled(tmp_path):
    clock = Clock()
    limits = Limits(
        heartbeat=1.0, beat=0.05, stall=3.0, cancel_grace=60.0, exit_grace=60.0, poll=0.02, clock=clock
    )
    with pytest.raises(WorkerStalled) as caught:
        run_worker(PYTHON, spec(test={"hang_at": 2}), tmp_path / "run", Context(), limits, Beats(clock, 0.5))
    assert caught.value.code == "worker_stalled"
    assert caught.value.params == {"seconds": 3}


def test_a_heartbeat_may_come_before_hello():
    beat = '{"v":1,"type":"heartbeat","job":"j","ts":"t"}'
    hello = '{"v":1,"type":"hello","job":"j","ts":"t","protocol":1,"pid":1,"device":"cpu"}'
    run = make_run([beat, hello, '{"v":1,"type":"done","job":"j","ts":"t","result":{}}'])
    assert run.follow() is False
    assert run.result == {}


def test_a_crash_becomes_worker_crashed_with_the_log_masked(tmp_path):
    with pytest.raises(WorkerCrashed) as caught:
        run_worker(PYTHON, spec(test={"crash_at": 2}), tmp_path / "run", Context(), FAST)
    assert caught.value.params["exit_code"] == 3
    assert "crash requested" in caught.value.params["stderr"]
    assert "hf_secretvalue123" not in caught.value.params["stderr"]
    assert "hf_***" in caught.value.params["stderr"]


def test_a_malformed_line_stops_the_worker(tmp_path):
    with pytest.raises(WorkerProtocol) as caught:
        run_worker(PYTHON, spec(test={"garbage_at": 1, "hang_at": 3}), tmp_path / "run", Context(), FAST)
    assert caught.value.params["reason"] == "line is not JSON"


def test_an_unknown_family_module_is_family_not_found(tmp_path):
    with pytest.raises(AppError) as caught:
        run_worker(PYTHON, spec(worker=str(tmp_path / "nope.py")), tmp_path / "run", Context(), FAST)
    assert caught.value.code == "family_not_found"
    assert caught.value.params == {"family": "fake-memory"}


def test_a_spec_of_another_protocol_is_refused_by_the_worker(tmp_path):
    with pytest.raises(AppError) as caught:
        run_worker(PYTHON, spec(protocol=99), tmp_path / "run", Context(), FAST)
    assert caught.value.code == "worker_protocol_mismatch"


def test_an_unknown_operation_is_reported(tmp_path):
    with pytest.raises(AppError) as caught:
        run_worker(PYTHON, spec("dance"), tmp_path / "run", Context(), FAST)
    assert caught.value.code == "worker_operation_unknown"


def test_a_family_exception_becomes_worker_error(tmp_path):
    with pytest.raises(WorkerError) as caught:
        run_worker(PYTHON, spec(params={"dim": "many"}), tmp_path / "run", Context(), FAST)
    assert caught.value.params["error"] == "ValueError"
    assert "traceback" in log_tail(tmp_path / "run" / "worker.log").lower()


def test_a_missing_python_is_worker_crashed(tmp_path):
    with pytest.raises(WorkerCrashed):
        run_worker(tmp_path / "no-python.exe", spec(), tmp_path / "run", Context(), FAST)


def test_a_hello_with_another_protocol_is_a_mismatch(tmp_path):
    run = make_run(['{"v":1,"type":"hello","job":"j","ts":"t","protocol":7,"pid":1,"device":"cpu"}'])
    with pytest.raises(WorkerProtocolMismatch):
        run.follow()


def test_the_first_line_must_be_hello():
    run = make_run(['{"v":1,"type":"log","job":"j","ts":"t","message":"m"}'])
    with pytest.raises(WorkerProtocol) as refused:
        run.follow()
    assert "hello" in refused.value.params["reason"]


def test_a_non_fatal_error_is_a_warning_and_a_registered_code_keeps_its_code():
    hello = '{"v":1,"type":"hello","job":"j","ts":"t","protocol":1,"pid":1,"device":"cpu"}'
    soft = '{"v":1,"type":"error","job":"j","ts":"t","code":"oom","params":{},"message":"m","fatal":false}'
    hard = (
        '{"v":1,"type":"error","job":"j","ts":"t","code":"device_unavailable",'
        '"params":{"device":"cuda:3"},"message":"m","fatal":true}'
    )
    run = make_run([hello, soft, hard])
    assert run.follow() is False
    assert run.warnings[0]["code"] == "oom"
    error = runner.failure(run.fatal)
    assert error.code == "device_unavailable" and error.params == {"device": "cuda:3"}


def test_the_end_of_the_output_without_a_final_line_ends_the_loop():
    run = make_run([])
    assert run.follow() is False
    assert run.result is None


class FakeProcess:
    pid = 0


def make_run(lines, limits=FAST, on_message=None):
    run = runner._Run(FakeProcess(), Context(), limits, on_message, Path("unused-cancel"))
    for text in lines:
        run.lines.put(text.encode())
    run.lines.put(None)
    return run


HELLO = '{"v":1,"type":"hello","job":"j","ts":"t","protocol":1,"pid":1,"device":"cpu"}'
LOG = '{"v":1,"type":"log","job":"j","ts":"t","message":"m"}'
DONE = '{"v":1,"type":"done","job":"j","ts":"t","result":{"ok":true}}'


def test_the_runner_passes_on_the_images_an_earlier_attempt_finished_and_ignores_a_wrong_count():
    line = '{{"v":1,"type":"progress","job":"j","ts":"t","phase":"predict","done":5,"total":9{}}}'
    run = make_run([HELLO, line.format(',"kept":4'), line.format(""), line.format(',"kept":true'), DONE])
    run.follow()
    assert run.context.kept == [4, 0, 0]


def test_a_sleep_of_the_computer_is_neither_a_silence_nor_a_stall():
    clock = Clock()
    limits = Limits(heartbeat=1.0, stall=3.0, poll=0.02, clock=clock)
    # the clock jumps far past the heartbeat and the stall between two turns, as on waking from standby
    run = make_run([HELLO, LOG, DONE], limits, Seen("log", partial(clock.advance, 10.0)))
    assert run.follow() is False
    assert run.result == {"ok": True}


def test_a_silence_after_a_sleep_of_the_computer_still_stops_the_worker():
    clock = Clock(step=0.25)
    limits = Limits(heartbeat=1.0, poll=0.02, clock=clock)
    run = runner._Run(FakeProcess(), Context(), limits, Seen("log", partial(clock.advance, 10.0)), Path("c"))
    for text in (HELLO, LOG):
        run.lines.put(text.encode())
    clock.start()
    with pytest.raises(WorkerTimeout):
        run.follow()


def test_mask_and_tail(tmp_path):
    assert mask_secrets("token hf_AbC123 here") == "token hf_*** here"
    log = tmp_path / "w.log"
    log.write_text("\n".join(str(n) for n in range(30)), encoding="utf-8")
    assert log_tail(log, 2) == "28\n29"
    assert log_tail(tmp_path / "missing.log") == ""


def test_kill_tree_ignores_a_process_that_is_gone():
    process = subprocess.Popen([sys.executable, "-c", "pass"])
    process.wait()
    kill_tree(process.pid, timeout=0.1)


CHILD = (
    "import subprocess, sys, time\n"
    "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
    "print(child.pid, flush=True)\n"
    "time.sleep(60)\n"
)


def test_kill_tree_stops_the_process_and_the_one_it_started():
    parent = subprocess.Popen([sys.executable, "-c", CHILD], stdout=subprocess.PIPE, text=True)
    try:
        child_pid = int((parent.stdout.readline() or "0").strip())
        assert psutil.pid_exists(child_pid)
        kill_tree(parent.pid, timeout=10)
        parent.wait(10)
        deadline = time.monotonic() + 10
        while psutil.pid_exists(child_pid) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not psutil.pid_exists(child_pid) or psutil.Process(child_pid).status() == psutil.STATUS_ZOMBIE
    finally:
        parent.kill()
        parent.stdout.close()


def test_a_worker_in_a_workspace_gets_the_caches_of_the_app(tmp_path):
    root = tmp_path / "ws"
    run_dir = root / "runs" / "j0001"
    run_dir.mkdir(parents=True)
    (root / "workspace.json").write_text("{}", encoding="utf-8")
    environment = runner.worker_environment(run_dir)
    assert environment["TORCH_HOME"] == str(root / "cache" / "torch")
    assert environment["HF_HOME"] == str(root / "cache" / "hf")
    assert environment["HF_HUB_CACHE"] == str(root / "cache" / "hf" / "hub")
    assert environment["PYTHONIOENCODING"] == "utf-8"


def test_a_worker_never_fetches_hub_kernels(tmp_path, monkeypatch):
    monkeypatch.setenv("USE_HUB_KERNELS", "YES")
    assert runner.worker_environment(tmp_path / "loose")["USE_HUB_KERNELS"] == "NO"
    assert runner.worker_environment()["USE_HUB_KERNELS"] == "NO"


def test_a_worker_outside_a_workspace_keeps_the_caches_it_had(tmp_path, monkeypatch):
    monkeypatch.setenv("TORCH_HOME", "kept")
    environment = runner.worker_environment(tmp_path / "loose")
    assert environment["TORCH_HOME"] == "kept"
    assert runner.workspace_of(tmp_path / "loose") is None
    assert runner.worker_environment()["TORCH_HOME"] == "kept"


def test_a_worker_that_runs_past_the_time_limit_is_stopped(tmp_path):
    clock = Clock()
    limits = Limits(
        heartbeat=100.0,
        beat=0.05,
        stall=1e6,
        cancel_grace=60.0,
        exit_grace=60.0,
        poll=0.02,
        max_seconds=120.0,
        clock=clock,
    )
    with pytest.raises(WorkerTimeLimit) as caught:  # a minute per heartbeat: three pass 120 s
        run_worker(PYTHON, spec(test={"hang_at": 2}), tmp_path / "run", Context(), limits, Beats(clock, 60.0))
    assert caught.value.code == "worker_time_limit" and caught.value.params == {"minutes": 2}


def test_the_time_limit_comes_from_the_settings_of_the_workspace(tmp_path):
    (tmp_path / "workspace.json").write_text("{}")
    (tmp_path / "settings.json").write_text('{"format_version": 1, "job_max_minutes": 3}')
    assert runner.default_limits(tmp_path / "runs" / "j1").max_seconds == 180.0
    assert runner.default_limits(tmp_path.parent / "elsewhere").max_seconds == 0.0


@pytest.mark.parametrize(
    ("params", "message", "code"),
    [
        ({"error": "OutOfMemoryError"}, "CUDA", "worker_out_of_gpu_memory"),
        (
            {"error": "RuntimeError"},
            "CUDA out of memory. Tried to allocate 2 GiB",
            "worker_out_of_gpu_memory",
        ),
        ({"error": "RuntimeError"}, "MPS backend out of memory", "worker_out_of_gpu_memory"),
        ({"error": "MemoryError"}, "", "worker_out_of_memory"),
        ({"error": "RuntimeError"}, "CPU: out of memory", "worker_out_of_memory"),
    ],
)
def test_an_out_of_memory_error_gets_its_own_plain_code(params, message, code):
    line = (
        '{"v":1,"type":"error","job":"j","ts":"t","code":"worker_error","fatal":true,'
        '"params":%s,"message":"%s"}'
    )
    found = runner.failure(runner.parse_line(line % (json.dumps(params), message)))
    assert isinstance(found, WorkerOutOfMemory) and found.code == code
    other = runner.failure(runner.parse_line(line % (json.dumps({"error": "ValueError"}), "bad")))
    assert other.code == "worker_error"


def test_a_crash_whose_log_says_the_memory_ran_out_is_out_of_memory(tmp_path):
    log = tmp_path / "worker.log"
    log.write_text("Traceback\nMemoryError\n")
    with pytest.raises(WorkerOutOfMemory) as system:
        runner._outcome(make_run([]), 1, log)
    log.write_text("Traceback\ntorch.OutOfMemoryError: CUDA out of memory.\n")
    with pytest.raises(WorkerOutOfMemory) as gpu:
        runner._outcome(make_run([]), 1, log)
    assert (system.value.code, gpu.value.code) == ("worker_out_of_memory", "worker_out_of_gpu_memory")


def test_a_fit_an_earlier_attempt_ended_is_not_run_again_while_its_inputs_are_the_same(tmp_path):
    dataset = tmp_path / "train.jsonl"
    dataset.write_text(json.dumps({"objects": [{"kind": "box", "class": "a", "bbox": [1, 2, 3, 4]}]}) + "\n")
    image = tmp_path / "i1.jpg"
    image.write_bytes(b"x")
    inputs = {"dataset": str(dataset), "classes": ["a"], "predict": [{"id": "i1", "path": str(image)}]}
    fit = {
        **spec("fit", family="fake-detect", worker=str(runner.WORKERS_DIR / "fake_detect.py")),
        "inputs": inputs,
        "out_dir": "out",
    }
    first = run_worker(PYTHON, fit, tmp_path / "run", Context(), FAST)
    assert first.hello and first.result["trained"] is True
    context = Context()
    again = run_worker(PYTHON, fit, tmp_path / "run", context, FAST)
    assert again.hello == {} and again.result == first.result  # no worker started
    assert context.phases == [("predict", "items")] and context.kept == [1] and context.updates == [(1, 1)]
    dataset.write_text(json.dumps({"objects": [{"kind": "box", "class": "a", "bbox": [0, 0, 2, 2]}]}) + "\n")
    changed = run_worker(PYTHON, fit, tmp_path / "run", Context(), FAST)
    assert changed.hello  # other examples: learned again
