import subprocess
import sys

import psutil

from continuous_learning.ml.catalog.pip_orphans import (
    empty_wheels,
    marker_path,
    read_marker,
    stop_leftover,
    sweep,
    track,
    untrack,
)


def sleeper():
    return subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])


def test_a_tracked_pip_is_stopped_at_the_next_start(tmp_path):
    marker = marker_path(tmp_path)
    process = sleeper()
    try:
        track(marker, process.pid)
        assert read_marker(marker)["pid"] == process.pid
        assert sweep(tmp_path) == []
        process.wait(10)
    finally:
        process.kill()
        process.wait()
    assert not marker.exists()


def test_a_marker_of_another_process_or_an_ended_one_stops_nothing(tmp_path):
    marker = marker_path(tmp_path)
    process = sleeper()
    try:
        track(marker, process.pid)
        data = read_marker(marker)
        marker.write_text(f'{{"pid": {process.pid}, "started": 1.0}}', encoding="utf-8")
        assert stop_leftover(marker) is False
        assert psutil.pid_exists(process.pid) and data is not None
    finally:
        process.kill()
        process.wait()
    track(marker, process.pid)  # ended: nothing to record
    assert stop_leftover(marker) is False
    marker.write_text("not json", encoding="utf-8")
    assert read_marker(marker) is None
    untrack(marker)
    assert not marker.exists()


def test_the_sweep_removes_only_empty_wheels(tmp_path):
    packages = tmp_path / "envs" / "ml" / "Lib" / "site-packages"
    packages.mkdir(parents=True)
    wheels = tmp_path / "cache" / "pip" / "wheels"
    wheels.mkdir(parents=True)
    empty, full, cached = packages / "a.whl", packages / "b.whl", wheels / "c.whl"
    empty.write_bytes(b"")
    full.write_bytes(b"x")
    cached.write_bytes(b"")
    assert sorted(empty_wheels(tmp_path)) == sorted([empty, cached])
    assert sorted(sweep(tmp_path)) == sorted([empty, cached])
    assert full.is_file() and not empty.exists() and not cached.exists()
