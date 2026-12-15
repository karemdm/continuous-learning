import dataclasses
import sys
import threading
from pathlib import Path

import pytest

from continuous_learning.core.errors_ml import DeviceUnavailable, FamilyNotFound, FamilyParamsInvalid
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.workspace import Workspace
from continuous_learning.ml.catalog.families import FAMILIES_DIR, Families, load_manifest
from continuous_learning.ml.catalog.self_check import build_spec, submit_self_check
from continuous_learning.ml.core.run_folder import run_dir
from continuous_learning.ml.core.runner import Limits
from continuous_learning.ml.envs.devices import DeviceProbe

WAIT = 30
FAST = Limits(heartbeat=10.0, cancel_grace=2.0, exit_grace=5.0, poll=0.02)


@pytest.fixture
def setup(tmp_path):
    with Workspace.open(tmp_path / "ws") as workspace:
        scheduler = Scheduler(workspace)
        scheduler.start()
        catalogue = Families()
        yield scheduler, catalogue, DeviceProbe(Path(sys.executable), catalogue.requires())
        scheduler.shutdown()


def test_the_self_check_runs_on_the_lane_of_its_device_end_to_end(setup):
    scheduler, catalogue, devices = setup
    best = devices.get().devices[0].id
    job = submit_self_check(scheduler, catalogue, devices, "p0001", limits=FAST)
    assert (job.kind, job.lane, job.device) == ("ml_self_check", best, best)
    assert job.params == {"family": "fake-memory", "device": best}
    done = scheduler.wait(job.id, WAIT)
    assert done.state == "done", (done.error_code, done.error_params)
    assert done.result["ok"] is True
    assert done.result["family"] == "fake-memory"
    assert done.result["cancelled"] is False
    assert len(done.result["worker_sha256"]) == 64
    assert not run_dir(scheduler.workspace.root, job.id).exists()


def test_a_self_check_can_be_cancelled(setup):
    scheduler, catalogue, devices = setup
    job = submit_self_check(
        scheduler, catalogue, devices, None, device="cpu", params={"delay_ms": 300}, limits=FAST
    )
    while scheduler.get(job.id).done == 0:
        threading.Event().wait(0.02)
    scheduler.cancel(job.id)
    done = scheduler.wait(job.id, WAIT)
    assert done.state == "cancelled"
    assert done.result["cancelled"] is True and done.result["steps"] < 10


def test_a_failed_self_check_keeps_its_log(setup):
    scheduler, catalogue, devices = setup
    family = dataclasses.replace(catalogue.families["fake-memory"], worker=FAMILIES_DIR / "missing.py")
    catalogue.families["fake-memory"] = family
    job = submit_self_check(scheduler, catalogue, devices, None, device="cpu", limits=FAST)
    failed = scheduler.wait(job.id, WAIT)
    assert (failed.state, failed.error_code) == ("failed", "family_not_found")
    assert (run_dir(scheduler.workspace.root, job.id) / "worker.log").is_file()


def test_refusals_happen_before_queueing(setup):
    scheduler, catalogue, devices = setup
    with pytest.raises(FamilyNotFound):
        submit_self_check(scheduler, catalogue, devices, None, family_id="cls-memory-none")
    with pytest.raises(DeviceUnavailable):
        submit_self_check(scheduler, catalogue, devices, None, device="cuda:9")
    with pytest.raises(FamilyParamsInvalid):
        submit_self_check(scheduler, catalogue, devices, None, params={"dim": 0})
    assert scheduler.list() == []


def test_the_spec_picks_the_variant_and_threads_of_the_device():
    family = load_manifest(FAMILIES_DIR / "fake-memory")
    spec = build_spec("j0001", family, "cpu", {"dim": 4})
    assert spec["variant"] == "sha256" and spec["threads"] >= 1 and spec["protocol"] == 1
    assert build_spec("j0001", family, "cuda:0", {})["threads"] == 0
