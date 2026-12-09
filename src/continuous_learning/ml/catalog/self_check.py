"""The ``ml_self_check`` job: run a family's ``self_check`` in a worker, end to end, on a device lane.

It exercises the whole chain without any data of the project: the device probe, the family catalogue, the
queue lane of the device, the worker subprocess and its protocol. With the fake family it works before PyTorch
is installed. The run folder is ``<workspace>/runs/<job id>/`` (short on purpose: Windows limits path
lengths); it is removed when the job succeeds or is cancelled and kept after a failure, for its
``worker.log``.
"""

import os
import shutil
from functools import partial
from pathlib import Path
from typing import Any

from continuous_learning.core.scheduler import Job, JobContext, Scheduler
from continuous_learning.core.storage import JsonObject
from continuous_learning.ml.catalog.families import (
    Families,
    Family,
    check_ready,
    resolve_params,
    runnable_kinds,
)
from continuous_learning.ml.core.protocol import PROTOCOL_VERSION
from continuous_learning.ml.core.runner import Limits, run_worker
from continuous_learning.ml.envs.devices import CPU, DeviceProbe, device_kind, resolve_device

SELF_CHECK = "ml_self_check"
OPERATION = "self_check"
RUNS_DIR = "runs"
DEFAULT_FAMILY = "fake-memory"
AUTO = "auto"


def run_dir(workspace_root: Path, job_id: str) -> Path:
    """Give the run folder of a job.

    Args:
        workspace_root: the workspace.
        job_id: the job id.

    Returns:
        ``<workspace>/runs/<job id>``.
    """
    return workspace_root / RUNS_DIR / job_id


def build_spec(
    job_id: str, family: Family, device: str, params: dict[str, Any], op: str = OPERATION
) -> JsonObject:
    """Write down everything a worker needs for one operation (no secrets).

    Args:
        job_id: the job id.
        family: the family.
        device: the device id.
        params: the resolved parameters.
        op: the operation.

    Returns:
        The spec.
    """
    variant = next(
        (item for item in family.variants if device_kind(device) in item.get("default_for", [])), None
    )
    return {
        "protocol": PROTOCOL_VERSION,
        "job": job_id,
        "op": op,
        "family": family.id,
        "family_version": family.version,
        "worker": str(family.worker),
        "variant": (variant or family.variants[0])["id"],
        "device": device,
        "threads": (os.cpu_count() or 1) if device == CPU else 0,
        "seed": 0,
        "params": params,
        "inputs": {},
        "out_dir": "out",
    }


def run_self_check(
    workspace_root: Path,
    python: Path,
    family: Family,
    device: str,
    params: dict[str, Any],
    limits: Limits | None,
    context: JobContext,
) -> JsonObject:
    """Run the job (the function the scheduler calls).

    Args:
        workspace_root: the workspace.
        python: the ML Python.
        family: the family.
        device: the device id (also the lane).
        params: the resolved parameters.
        limits: the watchdog times; None uses the defaults.
        context: the job context.

    Returns:
        ``{family, family_version, device, python, worker_sha256, cancelled, ok, checks...}``: the worker's
        result plus what its ``hello`` said.
    """
    folder = run_dir(workspace_root, context.job_id)
    spec = build_spec(context.job_id, family, device, params)
    outcome = run_worker(python, spec, folder, context, limits)
    shutil.rmtree(folder, ignore_errors=True)
    return {
        **outcome.result,
        "family": family.id,
        "family_version": family.version,
        "device": str(outcome.hello.get("device", device)),
        "python": str(outcome.hello.get("python", "")),
        "worker_sha256": str(outcome.hello.get("worker_sha256", "")),
        "cancelled": outcome.cancelled,
        "warnings": len(outcome.warnings),
    }


def submit_self_check(
    scheduler: Scheduler,
    families: Families,
    devices: DeviceProbe,
    project_id: str | None,
    family_id: str = DEFAULT_FAMILY,
    device: str = AUTO,
    params: dict[str, Any] | None = None,
    limits: Limits | None = None,
) -> Job:
    """Queue a self check of a family on the lane of its device.

    Args:
        scheduler: the job queue.
        families: the family catalogue.
        devices: the device probe of the ML Python.
        project_id: the project the job is shown with, or None.
        family_id: the family to check.
        device: ``auto`` or a device id.
        params: parameter values; the defaults of the device fill the rest.
        limits: the watchdog times; None uses the defaults.

    Returns:
        The queued job; its ``device`` is the resolved device.

    Raises:
        FamilyNotFound: if the family does not exist.
        DeviceUnavailable: if the device was not detected.
        MlPythonUnavailable: if the ML Python does not answer.
        FamilyNotInstalled: if the ML Python lacks a module of the family.
        FamilyDeviceNotSupported: if the family does not run on the device.
        FamilyLicenceGate: if its licence must be accepted first.
        FamilyParamsInvalid: if a parameter is unknown or out of range.
    """
    family = families.get(family_id)
    probe = devices.get()
    resolved_device = resolve_device(device, probe, runnable_kinds(family))
    check_ready(family, probe, resolved_device)
    resolved = resolve_params(family, params or {}, device_kind(resolved_device))
    run = partial(
        run_self_check, scheduler.workspace.root, devices.python, family, resolved_device, resolved, limits
    )
    job_params = {"family": family.id, "device": resolved_device}
    return scheduler.submit(SELF_CHECK, run, project_id, job_params, lane=resolved_device)
