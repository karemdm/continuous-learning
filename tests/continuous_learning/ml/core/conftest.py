"""Shared fakes of the core tests: a model card on disk, the device probe and a job queue."""

import json
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

from continuous_learning.ml.envs.devices import DeviceProbe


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
