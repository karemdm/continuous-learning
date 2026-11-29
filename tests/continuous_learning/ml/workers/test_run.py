import json
import subprocess
import sys

from continuous_learning.ml import runner


def run_script(*args, cwd):
    return subprocess.run(
        [sys.executable, str(runner.RUN_SCRIPT), *args], capture_output=True, text=True, cwd=cwd, timeout=60
    )


def test_without_a_spec_it_prints_the_usage(tmp_path):
    completed = run_script(cwd=tmp_path)
    assert completed.returncode == 2
    assert "usage" in completed.stderr


def test_a_spec_runs_to_one_final_line(tmp_path):
    spec = {
        "protocol": 1,
        "job": "j1",
        "op": "self_check",
        "family": "fake-memory",
        "worker": str(runner.WORKERS_DIR / "fake.py"),
    }
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    completed = run_script(str(path), cwd=tmp_path)
    assert completed.returncode == 0
    lines = [json.loads(line) for line in completed.stdout.splitlines()]
    assert lines[0]["type"] == "hello"
    assert lines[-1]["type"] == "done"
    assert lines[-1]["result"]["ok"] is True
