"""Shared fakes of the core tests: a model card on disk, the device probe, a job queue and run folders."""

import json
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

from continuous_learning.ml.envs.devices import DeviceProbe

WAIT = 60
OLD = 1_000_000_000  # a modification time no file written by the test has


def card(folder, number, **fields):
    models = folder / "models" / f"m{number}"
    models.mkdir(parents=True)
    (models / "card.json").write_text(json.dumps({"format_version": 1, "number": number, **fields}))


@pytest.fixture
def devices():
    return DeviceProbe(Path(sys.executable), [])


def queue(*states):
    return SimpleNamespace(
        list=lambda *_: [SimpleNamespace(kind=kind, state=state) for kind, state in states], hold=nullcontext
    )


def wait_for_files(folder: Path, count: int) -> None:
    deadline = time.monotonic() + WAIT
    while time.monotonic() < deadline:
        if folder.is_dir() and len(list(folder.glob("*.npz"))) >= count:
            return
        time.sleep(0.01)
    raise AssertionError(f"{folder} never had {count} files")


def keep_run_folders(real, path, *args, **kwargs):
    """``shutil.rmtree`` that leaves the run folders, so the test can look at what the worker wrote."""
    if Path(path).parent.name == "runs":
        return None
    return real(path, *args, **kwargs)
