"""Routes of the ML environment: what it is, the environment the application manages and its extras.

The managed environment is made, rebuilt and deleted here, and an extra is removed from it.

No answer carries a path or a size: only the kind of environment, the Python version, whether the application
can add packages to it and the extras installed with the families that use each one. Every action takes an id
of an allowlist (an extra of ``ml/catalog/extras.py``) and ``consent``, never a package name or a path.
"""

from collections.abc import Sequence

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field

from continuous_learning.core.config import Settings
from continuous_learning.ml.catalog.extras import (
    EXTRA_REQUIREMENTS,
    EXTRA_SOURCES,
    extra_licences,
    sharing_extras,
)
from continuous_learning.ml.catalog.families import Families, Family
from continuous_learning.ml.catalog.uninstall import extra_impact, submit_uninstall
from continuous_learning.ml.envs.devices import Probe
from continuous_learning.ml.envs.envs import (
    MANAGED,
    can_receive_packages,
    env_dir,
    env_kind,
    read_state,
    removable_extras,
    submit_create,
)
from continuous_learning.ml.envs.rebuild import DELETE, REBUILD, submit_change
from continuous_learning.web.api.deps import ACCEPTED, DevicesDep, FamiliesDep, ProjectsDep, SchedulerDep
from continuous_learning.web.api.projects.projects_api import Strict
from continuous_learning.web.api.system.jobs_api import JobOut, job_out

router = APIRouter(prefix="/api")


class ExtraOut(BaseModel):
    """An extra installed in the ML environment and the families that use it.

    ``removable`` tells whether the application can remove it (the managed environment recorded it and it has
    a package of its own); ``shared_with`` names, when it cannot, the recorded extras that also use its
    packages.
    """

    id: str
    families: list[str]
    removable: bool = False
    shared_with: list[str] = []


class ComponentOut(BaseModel):
    """What a component installs: the licences of its packages and where its main package comes from."""

    id: str
    licences: list[str]
    source: str


class MlEnvOut(BaseModel):
    """The ML environment.

    ``kind`` is ``managed`` (the environment of the application), ``external`` (named by
    ``CONTINUOUS_LEARNING_ML_PYTHON``; the application informs and never removes anything from it) or
    ``server`` (the Python of the server). ``can_install`` tells whether the application can add packages to
    it (a venv with pip). ``components`` describes every extra the application can install, installed or not.
    ``pending`` lists the extras of the managed environment that a canceled or failed rebuild did not install
    again: the next rebuild installs them.
    """

    kind: str
    python: str
    can_install: bool
    extras: list[ExtraOut]
    components: list[ComponentOut] = []
    pending: list[str] = []


class EnvsOut(BaseModel):
    """Answer of ``GET /api/envs``."""

    ml: MlEnvOut


class CreateIn(Strict):
    """Body of ``POST /api/envs/ml/create``: whether the person agreed to the environment being made."""

    consent: bool = False


class ChangeIn(Strict):
    """Body of ``POST /api/envs/ml/rebuild`` and ``DELETE /api/envs/ml``: whether the person agreed."""

    consent: bool = False


class UninstallIn(Strict):
    """Body of ``POST /api/ml/uninstall``.

    ``extra`` is an id of the table of extras; ``force`` is the reinforced consent asked when the current
    version of a type uses a family of the extra.
    """

    extra: str = Field(pattern=r"^[a-z][a-z0-9_]{0,31}$")
    consent: bool = False
    force: bool = False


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


def extras_out(
    extras: Sequence[str],
    users: dict[str, list[Family]],
    recorded: Sequence[str] = (),
    removable: frozenset[str] = frozenset(),
) -> list[ExtraOut]:
    """Describe the installed extras with the families that use each one.

    Args:
        extras: the installed extras.
        users: the families of each extra.
        recorded: the extras the managed environment recorded (empty for any other environment).
        removable: those of them the application can remove.

    Returns:
        One entry per extra, its family ids sorted; one that cannot be removed names the recorded extras that
        share its packages.
    """
    return [
        ExtraOut(
            id=extra,
            families=sorted(f.id for f in users.get(extra, [])),
            removable=extra in removable,
            shared_with=[] if extra in removable else sharing_extras(extra, recorded),
        )
        for extra in extras
    ]


@router.get("/envs")
def list_envs(request: Request, devices: DevicesDep, families: FamiliesDep) -> EnvsOut:
    """Describe the ML environment, without paths or sizes.

    Args:
        request: the request (its app holds the settings and the workspace).
        devices: the device probe.
        families: the catalogue.

    Returns:
        The kind of the environment, its Python version, whether the application can add packages to it and
        the extras installed with the families that use each one: those the managed environment records and
        those the probe finds (an extra whose packages came with another one included), each with whether it
        can be removed, and the licences and source of every component.
    """
    settings: Settings = request.app.state.settings
    root = request.app.state.workspace.root
    probe = devices.get()
    kind = env_kind(devices.python, settings.ml_python, root)
    users = families_by_extra(families)
    state = read_state(env_dir(root)) if kind == MANAGED else None
    recorded = state.extras if state else ()
    extras = sorted({*recorded, *found_extras(users, probe)})
    removable = removable_extras(settings.ml_python, root, devices.python)
    return EnvsOut(
        ml=MlEnvOut(
            kind=kind,
            python=probe.python_version,
            can_install=can_receive_packages(devices.python),
            extras=extras_out(extras, users, recorded, removable),
            pending=list(state.pending) if state else [],
            components=[
                ComponentOut(id=extra, licences=extra_licences(extra), source=EXTRA_SOURCES.get(extra, ""))
                for extra in sorted(EXTRA_REQUIREMENTS)
            ],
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
        ``ml_env_create_consent_required``, ``ml_env_external``
        (``CONTINUOUS_LEARNING_ML_PYTHON`` names another environment) or
        ``ml_env_busy`` (another ML job is waiting or running).
    """
    settings: Settings = request.app.state.settings
    return job_out(submit_create(scheduler, devices, settings.ml_python, body.consent))


@router.post("/envs/ml/rebuild", status_code=ACCEPTED)
def rebuild_ml_env(request: Request, body: ChangeIn, scheduler: SchedulerDep, devices: DevicesDep) -> JobOut:
    """Queue the rebuild of the managed environment: made again with the extras its state recorded.

    Args:
        request: the request (its app holds the settings).
        body: ``consent``.
        scheduler: the job queue.
        devices: the device probe.

    Returns:
        202 with the queued ``ml_env_rebuild`` job; 409 ``ml_env_rebuild_consent_required``,
        ``ml_env_external`` or ``ml_env_busy``.
    """
    settings: Settings = request.app.state.settings
    return job_out(submit_change(scheduler, devices, settings.ml_python, body.consent, REBUILD))


@router.delete("/envs/ml", status_code=ACCEPTED)
def delete_ml_env(request: Request, body: ChangeIn, scheduler: SchedulerDep, devices: DevicesDep) -> JobOut:
    """Queue the deletion of the managed environment; the ML Python is the Python of the server again.

    Only ``<home>/envs/ml`` is deleted; trained versions, labels and images stay.

    Args:
        request: the request (its app holds the settings).
        body: ``consent``.
        scheduler: the job queue.
        devices: the device probe.

    Returns:
        202 with the queued ``ml_env_delete`` job; 409 ``ml_env_delete_consent_required``,
        ``ml_env_external`` or ``ml_env_busy``.
    """
    settings: Settings = request.app.state.settings
    return job_out(submit_change(scheduler, devices, settings.ml_python, body.consent, DELETE))


@router.post("/ml/uninstall", status_code=ACCEPTED)
def uninstall_extra(
    request: Request,
    body: UninstallIn,
    scheduler: SchedulerDep,
    devices: DevicesDep,
    families: FamiliesDep,
    projects: ProjectsDep,
) -> JobOut:
    """Queue the removal of an extra from the managed environment.

    Only the packages no other installed extra, no core package and not the application need are removed;
    trained versions, labels and images stay, and the versions of its families show "needs reinstall".

    Args:
        request: the request (its app holds the settings).
        body: the extra, ``consent`` and ``force``.
        scheduler: the job queue.
        devices: the device probe.
        families: the catalogue.
        projects: the projects (to count the versions that stop working).

    Returns:
        202 with the queued ``ml_uninstall_extra`` job; 409 ``uninstall_consent_required`` (with ``versions``,
        ``current`` and ``projects``: what stops working), ``extra_in_use`` (a current version uses it and
        ``force`` is false), ``ml_env_external`` or ``ml_env_busy``; 422 ``invalid_request`` for an extra
        that is unknown or that the managed environment did not record.
    """
    settings: Settings = request.app.state.settings
    impact = extra_impact(projects, families, body.extra)
    setting = settings.ml_python
    return job_out(
        submit_uninstall(scheduler, devices, impact, setting, body.extra, body.consent, body.force)
    )
