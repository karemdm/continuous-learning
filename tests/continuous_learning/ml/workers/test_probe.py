import json
import subprocess
import sys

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
