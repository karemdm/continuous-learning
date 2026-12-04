"""Routes of the ML environment: what it is, and making the environment the application manages.

No answer carries a path or a size: only the kind of environment, the Python version, whether the application
can add packages to it and the extras installed with the families that use each one.
"""

from collections.abc import Sequence

from fastapi import APIRouter, Request
from pydantic import BaseModel

from continuous_learning.core.config import Settings
from continuous_learning.ml.devices import Probe
from continuous_learning.ml.envs import (
    MANAGED,
    can_receive_packages,
    env_dir,
    env_kind,
    read_state,
    submit_create,
)
from continuous_learning.ml.families import Families, Family
from continuous_learning.web.api.jobs_api import JobOut, SchedulerDep, job_out
from continuous_learning.web.api.ml_api import DevicesDep, FamiliesDep

router = APIRouter(prefix="/api")
ACCEPTED = 202


class ExtraOut(BaseModel):
    """An extra installed in the ML environment and the families that use it."""

    id: str
    families: list[str]


class MlEnvOut(BaseModel):
    """The ML environment.

    ``kind`` is ``managed`` (the environment of the application), ``external`` (named by
    ``CONTINUOUS_LEARNING_ML_PYTHON``; the application informs and never removes anything from it) or
    ``server`` (the Python of the server). ``can_install`` tells whether the application can add packages to
    it (a venv with pip).
    """

    kind: str
    python: str
    can_install: bool
    extras: list[ExtraOut]


class EnvsOut(BaseModel):
    """Answer of ``GET /api/envs``."""

    ml: MlEnvOut


class CreateIn(BaseModel):
    """Body of ``POST /api/envs/ml/create``: whether the person agreed to the environment being made."""

    consent: bool = False


def families_by_extra(families: Families) -> dict[str, list[Family]]:
    """Group the families by the extra they need.

    Args:
        families: the catalogue.

    Returns:
        For each extra, the families that need it.
    """
    found: dict[str, list[Family]] = {}
    for family in families.select():
        if family.extra:
            found.setdefault(family.extra, []).append(family)
    return found


def found_extras(users: dict[str, list[Family]], probe: Probe) -> list[str]:
    """Tell which extras an environment the application did not fill has, from what the probe found.

    Args:
        users: the families of each extra.
        probe: the answer of the ML Python.

    Returns:
        The extras one of whose families finds every module it needs, sorted; none when the probe failed.
    """
    if not probe.ok:
        return []
    return sorted(
        extra for extra, items in users.items() if any(not probe.missing(f.requires) for f in items)
    )


def extras_out(extras: Sequence[str], users: dict[str, list[Family]]) -> list[ExtraOut]:
    """Describe the installed extras with the families that use each one.

    Args:
        extras: the installed extras.
        users: the families of each extra.

    Returns:
        One entry per extra, its family ids sorted.
    """
    return [ExtraOut(id=extra, families=sorted(f.id for f in users.get(extra, []))) for extra in extras]


@router.get("/envs")
def list_envs(request: Request, devices: DevicesDep, families: FamiliesDep) -> EnvsOut:
    """Describe the ML environment, without paths or sizes.

    Args:
        request: the request (its app holds the settings and the workspace).
        devices: the device probe.
        families: the catalogue.

    Returns:
        The kind of the environment, its Python version, whether the application can add packages to it and
        the extras installed with the families that use each one: those the managed environment records, or
        what the probe finds in any other environment.
    """
    settings: Settings = request.app.state.settings
    root = request.app.state.workspace.root
    probe = devices.get()
    kind = env_kind(devices.python, settings.ml_python, root)
    users = families_by_extra(families)
    extras = list(read_state(env_dir(root)).extras) if kind == MANAGED else found_extras(users, probe)
    return EnvsOut(
        ml=MlEnvOut(
            kind=kind,
            python=probe.python_version,
            can_install=can_receive_packages(devices.python),
            extras=extras_out(extras, users),
        )
    )


@router.post("/envs/ml/create", status_code=ACCEPTED)
def create_ml_env(request: Request, body: CreateIn, scheduler: SchedulerDep, devices: DevicesDep) -> JobOut:
    """Queue the making of the ML environment the application manages (``<home>/envs/ml``).

    When the job ends the environment is the ML Python and the probe has run in it; extras are installed in it
    afterwards (``POST /api/ml/install``). An environment that already exists is kept as it is.

    Args:
        request: the request (its app holds the settings).
        body: ``consent`` (true after the person agreed).
        scheduler: the job queue.
        devices: the device probe.

    Returns:
        202 with the queued ``ml_env_create`` job (the one already waiting or running, if any); 409
        ``install_consent_required``, ``ml_env_external`` (``CONTINUOUS_LEARNING_ML_PYTHON`` names another
        environment) or ``ml_env_busy`` (another ML job is waiting or running).
    """
    settings: Settings = request.app.state.settings
    return job_out(submit_create(scheduler, devices, settings.ml_python, body.consent))
