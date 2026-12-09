import json
import subprocess
import sys

import pytest

from continuous_learning.ml.envs.devices import PROBE_SCRIPT
from continuous_learning.ml.workers import probe


def test_module_version_does_not_import_and_tells_missing_modules():
    assert probe.module_version("json") == "installed"
    assert probe.module_version("numpy")
    assert probe.module_version("surely_not_a_module") is None
    assert probe.module_version("..bad") is None


def test_the_report_has_the_cpu_last():
    report = probe.probe(["numpy"])
    assert report["probe"] == probe.PROBE_VERSION
    assert report["devices"][-1]["id"] == "cpu"
    assert report["modules"]["numpy"]


def test_the_script_prints_one_json_line():
    completed = subprocess.run(
        [sys.executable, str(PROBE_SCRIPT), "numpy"], capture_output=True, text=True, timeout=120, check=True
    )
    assert json.loads(completed.stdout)["executable"]


@pytest.mark.gpu
def test_on_a_gpu_each_cuda_device_comes_before_the_cpu_with_its_name_and_memory(cuda_python):
    completed = subprocess.run(
        [cuda_python, str(PROBE_SCRIPT), "torch"], capture_output=True, text=True, timeout=300, check=True
    )
    report = json.loads(completed.stdout)
    gpus = [device for device in report["devices"] if device["kind"] == "cuda"]
    assert report["torch"] and report["torch_error"] == "" and report["modules"]["torch"]
    assert gpus and report["devices"][: len(gpus)] == gpus
    assert [device["id"] for device in gpus] == [f"cuda:{index}" for index in range(len(gpus))]
    assert all(device["name"] and device["memory_mb"] > 0 and device["threads"] is None for device in gpus)
    assert report["devices"][-1]["id"] == "cpu"
