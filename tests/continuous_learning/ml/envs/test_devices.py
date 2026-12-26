import sys
import threading
from pathlib import Path

import pytest

from continuous_learning.core.errors_ml import DeviceUnavailable
from continuous_learning.ml.envs import devices
from continuous_learning.ml.envs.devices import (
    Device,
    DeviceProbe,
    Probe,
    best_device,
    device_kind,
    parse_probe,
    resolve_device,
    run_probe,
    short_name,
    sort_devices,
)
from continuous_learning.paths import PACKAGE_DIR

PYTHON = Path(sys.executable)


def answer(*items, modules=None):
    return {"python": "3.12.0", "torch": "2.9.0", "devices": list(items), "modules": modules or {}}


GPU0 = {"id": "cuda:0", "name": "RTX", "memory_mb": 8192}
GPU1 = {"id": "cuda:1", "name": "RTX 2", "memory_mb": 4096}
MPS = {"id": "mps", "name": "Apple MPS"}
CPU = {"id": "cpu", "name": "x86", "threads": 8}


def test_the_probe_runs_in_the_ml_python_and_finds_at_least_the_cpu():
    probe = run_probe(PYTHON, ["numpy", "surely_not_a_module"])
    assert probe.ok is True
    assert probe.python == str(PYTHON)
    assert probe.python_version.startswith("3.")
    assert probe.devices[-1].kind == "cpu"
    assert probe.devices[-1].threads
    assert probe.modules["numpy"]
    assert probe.modules["surely_not_a_module"] is None
    assert probe.missing(["numpy", "surely_not_a_module"]) == ["surely_not_a_module"]


def test_a_python_that_does_not_exist_gives_the_cpu_and_an_error(tmp_path):
    probe = run_probe(tmp_path / "python.exe", ["numpy"])
    assert probe.ok is False
    assert probe.error_code == "ml_python_unavailable"
    assert probe.error_params == {}  # the path and the reason go to the log only
    assert [device.id for device in probe.devices] == ["cpu"]
    assert probe.missing(["numpy"]) == ["numpy"]


def test_the_python_path_goes_to_the_log_and_not_to_the_message(caplog, tmp_path):
    missing = tmp_path / "python.exe"
    with caplog.at_level("WARNING"):
        run_probe(missing, ["numpy"])
    assert str(missing.parent) in caplog.text
    for language in ("en", "pt"):
        text = (PACKAGE_DIR / "i18n" / f"{language}.json").read_text(encoding="utf-8")
        line = next(row for row in text.splitlines() if '"error.ml_python_unavailable"' in row)
        assert "{path}" not in line and "{reason}" not in line


def test_a_probe_that_prints_nonsense_is_unavailable(monkeypatch, tmp_path):
    script = tmp_path / "probe.py"
    script.write_text("print('{\"devices\": 3}')\n", encoding="utf-8")
    monkeypatch.setattr(devices, "PROBE_SCRIPT", script)
    probe = run_probe(PYTHON)
    assert probe.ok is False and probe.error_code == "ml_python_unavailable"


def test_a_probe_that_fails_logs_its_stderr_without_secrets(monkeypatch, tmp_path, caplog):
    script = tmp_path / "probe.py"
    script.write_text("import sys\nsys.stderr.write('boom hf_TOKEN1\n')\nsys.exit(4)\n", encoding="utf-8")
    monkeypatch.setattr(devices, "PROBE_SCRIPT", script)
    with caplog.at_level("WARNING"):
        probe = run_probe(PYTHON)
    assert "boom" in caplog.text and "hf_TOKEN1" not in caplog.text
    assert "reason" not in probe.error_params


def test_devices_are_sorted_cuda_then_mps_then_cpu():
    probe = parse_probe(PYTHON, answer(CPU, MPS, GPU1, GPU0))
    assert probe.device_ids() == ["cuda:0", "cuda:1", "mps", "cpu"]
    assert probe.devices[0] == Device("cuda:0", "cuda", "RTX", 8192, None)
    assert best_device(probe) == "cuda:0"


def test_without_a_gpu_auto_is_the_cpu_and_the_cpu_is_always_there():
    probe = parse_probe(PYTHON, answer(MPS))
    assert probe.device_ids() == ["mps", "cpu"]
    assert resolve_device("auto", parse_probe(PYTHON, answer())) == "cpu"
    assert best_device(Probe(python="p", ok=False)) == "cpu"


def test_resolve_device_checks_the_device_exists():
    probe = parse_probe(PYTHON, answer(GPU0, CPU))
    assert resolve_device("auto", probe) == "cuda:0"
    assert resolve_device("cpu", probe) == "cpu"
    with pytest.raises(DeviceUnavailable):
        resolve_device("cuda:1", probe)
    with pytest.raises(DeviceUnavailable):
        resolve_device("gpu", probe)


def test_device_kind():
    assert [device_kind(name) for name in ("cpu", "mps", "cuda:3")] == ["cpu", "mps", "cuda"]
    with pytest.raises(DeviceUnavailable):
        device_kind("tpu")


def test_sort_devices_keeps_every_device():
    items = (Device("cpu", "cpu", "c"), Device("cuda:2", "cuda", "g"), Device("cuda:10", "cuda", "h"))
    assert [device.id for device in sort_devices(items)] == ["cuda:2", "cuda:10", "cpu"]


def test_the_cached_probe_runs_once_until_refresh(monkeypatch):
    calls = []

    def fake(python, modules, timeout):
        calls.append(modules)
        return Probe(python=str(python), ok=True, devices=(devices.core_cpu(),))

    monkeypatch.setattr(devices, "run_probe", fake)
    cached = DeviceProbe(PYTHON, ["timm", "numpy", "timm"])
    assert cached.get() is cached.get()
    cached.get(refresh=True)
    assert calls == [("numpy", "timm"), ("numpy", "timm")]


def test_the_default_ml_python_is_the_server_python():
    assert devices.default_ml_python() == PYTHON


class TorchProbes:
    """A stand-in for ``run_probe`` whose torch is a given build; the full probe waits for ``release``."""

    def __init__(self, torch):
        self.torch = torch
        self.calls = []
        self.started = threading.Event()
        self.release = threading.Event()

    def __call__(self, python, modules, timeout, quick=False):
        self.calls.append(quick)
        self.started.set()
        if not quick:
            self.release.wait(timeout=10)
        return Probe(python=str(python), ok=True, torch=self.torch, devices=(devices.core_cpu(),))


@pytest.mark.parametrize("torch", [None, "2.9.0+cpu"])
def test_warm_answers_without_importing_torch_when_there_is_no_gpu_build_then_runs_the_full_probe(
    monkeypatch, torch
):
    fake = TorchProbes(torch)
    monkeypatch.setattr(devices, "run_probe", fake)
    cached = DeviceProbe(PYTHON, ["numpy"])
    thread = cached.warm()
    assert fake.started.wait(timeout=10)  # the warm thread holds the lock first
    quick = cached.get()  # no wait for the full probe
    assert quick.ok is True and fake.calls[0] is True
    fake.release.set()
    thread.join(timeout=10)
    assert fake.calls == [True, False]
    assert cached.get() is not quick


def test_warm_with_a_gpu_build_of_torch_waits_for_the_full_probe(monkeypatch):
    fake = TorchProbes("2.9.0+cu126")
    fake.release.set()
    monkeypatch.setattr(devices, "run_probe", fake)
    cached = DeviceProbe(PYTHON, ["numpy"])
    cached.warm().join(timeout=10)
    assert fake.calls == [True, False]
    assert cached.get() is cached.get()
    assert fake.calls == [True, False]


def test_only_a_missing_torch_or_a_cpu_build_make_the_quick_probe_whole():
    assert devices.whole_without_torch(Probe(str(PYTHON), ok=True))
    assert devices.whole_without_torch(Probe(str(PYTHON), ok=True, torch="2.9.0+cpu"))
    assert not devices.whole_without_torch(Probe(str(PYTHON), ok=True, torch="2.9.0"))
    assert not devices.whole_without_torch(Probe(str(PYTHON), ok=False))


def probe_with(*items, ok=True):
    return Probe(python=str(PYTHON), ok=ok, devices=(*items, devices.core_cpu()))


def test_a_good_answer_is_kept_for_the_next_start_but_only_for_the_same_python_and_modules(
    monkeypatch, tmp_path
):
    calls = []

    def fake(python, modules, timeout):
        calls.append(modules)
        return probe_with(Device("cuda:0", "cuda", "RTX"))

    monkeypatch.setattr(devices, "run_probe", fake)
    cache = tmp_path / "cache" / "probe.json"
    first = DeviceProbe(PYTHON, ["numpy"], cache=cache).get()
    assert DeviceProbe(PYTHON, ["numpy"], cache=cache).get() == first
    assert calls == [("numpy",)]  # the second start read the file
    DeviceProbe(PYTHON, ["timm"], cache=cache).get()
    DeviceProbe(PYTHON.parent, ["numpy"], cache=cache).get()
    cache.write_text("{damaged", encoding="utf-8")
    DeviceProbe(PYTHON, ["numpy"], cache=cache).get()
    assert len(calls) == 4


def test_a_failed_probe_is_not_kept(monkeypatch, tmp_path):
    monkeypatch.setattr(devices, "run_probe", lambda python, modules, timeout: probe_with(ok=False))
    cache = tmp_path / "probe.json"
    DeviceProbe(PYTHON, cache=cache).get()
    assert not cache.exists()


def test_a_failed_probe_is_asked_again_after_a_pause(monkeypatch):
    answers = iter([probe_with(ok=False), probe_with()])
    monkeypatch.setattr(devices, "run_probe", lambda python, modules, timeout: next(answers))
    cached = DeviceProbe(PYTHON)
    assert cached.get().ok is False
    assert cached.get().ok is False  # the same failed answer: no new probe yet
    cached._failed_at -= devices.PROBE_RETRY  # the pause has gone by
    assert cached.get().ok is True


def test_a_renewal_that_fails_keeps_the_good_answer(monkeypatch, tmp_path):
    cache = tmp_path / "probe.json"
    monkeypatch.setattr(devices, "run_probe", lambda python, modules, timeout: probe_with())
    kept = DeviceProbe(PYTHON, cache=cache).get()
    monkeypatch.setattr(devices, "run_probe", lambda python, modules, timeout: probe_with(ok=False))
    restarted = DeviceProbe(PYTHON, cache=cache)
    restarted.warm().join(timeout=10)
    assert restarted.get() == kept


def test_warm_with_a_kept_answer_serves_it_while_the_python_answers_again(monkeypatch, tmp_path):
    release = threading.Event()
    fresh = probe_with(Device("cuda:1", "cuda", "New"))

    def fake(python, modules, timeout):
        release.wait(timeout=10)
        return fresh

    cache = tmp_path / "probe.json"
    monkeypatch.setattr(devices, "run_probe", lambda python, modules, timeout: probe_with())
    kept = DeviceProbe(PYTHON, cache=cache).get()
    monkeypatch.setattr(devices, "run_probe", fake)
    restarted = DeviceProbe(PYTHON, cache=cache)
    thread = restarted.warm()
    assert restarted.get() == kept  # no wait for the probe that still runs
    release.set()
    thread.join(timeout=10)
    assert restarted.get() == fresh


@pytest.mark.parametrize(
    ("kind", "name", "short"),
    [
        ("cpu", "Intel64 Family 6 Model 186 Stepping 3, GenuineIntel", "Intel"),
        ("cpu", "Intel(R) Core(TM) i7-1185G7 CPU @ 3.00GHz", "Intel Core i7"),
        ("cpu", "Intel(R) Core(TM) Ultra 7 155H", "Intel Core Ultra 7"),
        ("cpu", "Intel(R) Xeon(R) W-2245 CPU @ 3.90GHz", "Intel Xeon W"),
        ("cpu", "AMD Ryzen 7 5800X 8-Core Processor", "AMD Ryzen 7"),
        ("cpu", "AMD64 Family 25 Model 33 Stepping 0, AuthenticAMD", "AMD"),
        ("cpu", "AMD EPYC 7763 64-Core Processor", "AMD EPYC"),
        ("cpu", "AMD Ryzen Threadripper 3970X 32-Core Processor", "AMD Ryzen Threadripper"),
        ("cpu", "AMD Ryzen Threadripper PRO 5995WX", "AMD Ryzen Threadripper Pro"),
        ("cpu", "Intel(R) N100", "Intel N100"),
        ("cpu", "Snapdragon(R) X Elite - X1E78100 - Qualcomm(R) Oryon(TM) CPU", "Qualcomm Snapdragon X"),
        ("cpu", "Qualcomm Technologies Inc ARMv8", "Qualcomm"),
        ("cpu", "Apple M2 Pro", "Apple M2 Pro"),
        ("cpu", "x86_64", ""),
        ("cuda", "NVIDIA GeForce RTX 3060", "GeForce RTX 3060"),
        ("mps", "Apple M1", "Apple M1"),
    ],
)
def test_a_device_has_a_short_name_without_the_raw_processor_codes(kind, name, short):
    device_id = {"cpu": "cpu", "cuda": "cuda:0", "mps": "mps"}[kind]
    found = short_name(Device(device_id, kind, name))
    assert found == short and "Family" not in found and "Stepping" not in found


def test_auto_never_falls_to_a_kind_the_family_does_not_run_on():
    probe = parse_probe(PYTHON, answer(GPU0, CPU))
    assert resolve_device("auto", probe, {"cuda", "mps"}) == "cuda:0"
    assert resolve_device("auto", probe, {"cpu"}) == "cpu"
    cpu_only = parse_probe(PYTHON, answer())
    assert resolve_device("auto", cpu_only, {"cuda"}) == "cpu"


class Answers:
    """A stand-in for ``run_probe`` that records which Python it ran in."""

    def __init__(self):
        self.pythons = []

    def __call__(self, python, modules, timeout):
        self.pythons.append(python)
        return Probe(python=str(python), ok=True, devices=(devices.core_cpu(),))


def test_use_switches_the_ml_python_and_runs_the_probe_again(monkeypatch):
    answers = Answers()
    monkeypatch.setattr(devices, "run_probe", answers)
    cached = DeviceProbe(PYTHON, ["numpy"])
    cached.get()
    other = Path("managed") / "python"
    cached.use(other)
    assert cached.python == other and cached.get().python == str(other)
    assert answers.pythons == [PYTHON, other]


@pytest.mark.gpu
def test_on_a_gpu_auto_picks_the_first_cuda_device_and_a_missing_one_is_refused(cuda_python):
    probe = run_probe(Path(cuda_python), ["torch"])
    gpus = [device for device in probe.devices if device.kind == "cuda"]
    assert probe.ok is True and probe.torch and probe.missing(["torch"]) == []
    assert gpus and probe.device_ids()[: len(gpus)] == [f"cuda:{index}" for index in range(len(gpus))]
    assert best_device(probe) == resolve_device("auto", probe) == "cuda:0"
    assert resolve_device("auto", probe, kinds=("cpu",)) == "cpu"
    assert resolve_device("cuda:0", probe) == "cuda:0"
    assert all(device.name and device.memory_mb for device in gpus)
    with pytest.raises(DeviceUnavailable):
        resolve_device(f"cuda:{len(gpus)}", probe)
