"""Routes of the ML plumbing: the devices, the family catalogue and a self check that runs a worker."""

from functools import partial
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Query, Request
from pydantic import BaseModel, Field

from continuous_learning.core.errors_labels import InvalidRequest
from continuous_learning.core.errors_ml import ComponentNotFound
from continuous_learning.ml.catalog.component_types import Component, Variant
from continuous_learning.ml.catalog.components import Components, variant_parts
from continuous_learning.ml.catalog.extras import STANDALONE_EXTRAS
from continuous_learning.ml.catalog.families import (
    NEEDS_EXTRA,
    PREFIXES,
    Family,
    availability,
    resolve_params,
)
from continuous_learning.ml.catalog.install import can_install, submit_install
from continuous_learning.ml.catalog.weights import consent_error, missing_weights
from continuous_learning.ml.catalog.weights_states import WEIGHTS_STATES, family_variants
from continuous_learning.ml.envs.devices import DEVICE_KINDS, DeviceProbe, best_device, short_name
from continuous_learning.ml.envs.envs import removable_extras
from continuous_learning.web.api.deps import (
    ACCEPTED,
    ComponentsDep,
    DevicesDep,
    FamiliesDep,
    ProjectsDep,
    SchedulerDep,
)
from continuous_learning.web.api.projects.projects_api import Strict
from continuous_learning.web.api.system.jobs_api import JobOut, job_out

router = APIRouter(prefix="/api")


class MlPythonOut(BaseModel):
    """The Python that runs the workers and whether it answered the probe."""

    path: str
    ok: bool
    python: str
    torch: str | None
    torch_error: str
    error_code: str | None
    error_params: dict[str, Any]


class DeviceOut(BaseModel):
    """A device: ``cpu``, ``mps`` or ``cuda:N`` (also the name of its queue lane)."""

    id: str
    kind: str
    name: str
    memory_mb: int | None
    threads: int | None
    short_name: str = ""


class DevicesOut(BaseModel):
    """Answer of ``GET /api/devices``: ``auto`` is the device a job asking for ``auto`` gets."""

    ml_python: MlPythonOut
    devices: list[DeviceOut]
    auto: str
    lanes: list[str]


class FamilyOut(BaseModel):
    """A family of the catalogue with what it can do with the available devices.

    ``status`` is ``installed``, ``needs_extra`` (install ``extra``; ``missing`` lists the modules),
    ``not_available`` (no detected device it runs on) or ``licence_gate``. ``defaults`` gives, per device
    kind (``cpu``, ``mps``, ``cuda``), the variant and the parameter values a job gets when it names none.
    ``group`` is the group the picker shows it under and ``recommended_for`` the device kinds it is the
    recommended family on. ``provides_scores`` is true for a family whose ``region_probs`` are real per-pixel
    probabilities, so the review shows the threshold slider and the region levels only then. For
    ``needs_extra``, ``can_install`` says whether the application installs the extra itself
    (``POST /api/ml/install``); the screen never shows a command to run.
    """

    id: str
    version: int
    functionality: str
    approach: str
    name: dict[str, str]
    summary: dict[str, str]
    maturity: str
    extra: str
    requires: list[str]
    licence: dict[str, Any]
    devices: dict[str, str]
    needs: dict[str, Any]
    produces: list[str]
    operations: dict[str, dict[str, Any]]
    variants: list[dict[str, Any]]
    params: dict[str, Any]
    status: str
    missing: list[str]
    usable_devices: list[str]
    recommended_device: str | None
    defaults: dict[str, dict[str, Any]]
    group: str = "other"
    recommended_for: list[str] = Field(default_factory=list)
    provides_scores: bool = False
    can_install: bool = False
    can_remove: bool = False


class DamagedFamilyOut(BaseModel):
    """A family folder whose manifest is invalid (never offered)."""

    id: str
    field: str
    reason: str


class FamiliesOut(BaseModel):
    """Answer of ``GET /api/families``."""

    families: list[FamilyOut]
    damaged: list[DamagedFamilyOut]
    test_families: bool = False


class InstallIn(Strict):
    """Body of ``POST /api/ml/install``: the family to make usable and whether the person agreed."""

    family: str
    consent: bool = False


class InstallExtraIn(Strict):
    """Body of ``POST /api/ml/install-extra``: the extra and whether the person agreed."""

    extra: str
    consent: bool = False


def variant_weights(
    root: Path, components: Components, variant: dict[str, Any], backbone: str | None = None
) -> dict[str, Any] | None:
    """Tell whether the pretrained weights (and the model code) of a variant of a family are downloaded.

    The page reads this before it sends a training, so that it asks for the consent itself instead of getting
    the ``weights_consent_required`` answer, and drops the notice of the first download once they are here.

    Args:
        root: the workspace.
        components: the component catalogue.
        variant: the variant of the family (its ``component_variant`` names the component variant).
        backbone: the first component of the family, for a variant that names none (``cls-memory-dinov2``
            runs the variant of the same id of ``dinov2``), or None.

    Returns:
        The component and variant ids, whether the weights are cached, their size and licence (as
        ``parts_weights``); None when the variant has no weights or its component is unknown.
    """
    if variant.get("component_variants"):
        return parts_weights(root, components, variant)
    try:
        named = variant.get("component_variant") or (f"{backbone}:{variant.get('id')}" if backbone else "")
        component, component_variant = components.find(str(named))
    except ComponentNotFound:
        return None
    if component_variant is None or component_variant.weights is None:
        return None
    return download_state(root, [(component, component_variant)])


def parts_weights(root: Path, components: Components, variant: dict[str, Any]) -> dict[str, Any] | None:
    """Tell whether the weights of a variant that uses several components (``component_variants``) are here.

    Args:
        root: the workspace.
        components: the component catalogue.
        variant: the variant of the family.

    Returns:
        As ``download_state``; None when a component is unknown or none has weights.
    """
    try:
        parts = [item for item in variant_parts(components, variant) if item[1].weights is not None]
    except ComponentNotFound:
        return None
    if not parts:
        return None
    return download_state(root, parts)


def download_state(root: Path, parts: list[tuple[Component, Variant]]) -> dict[str, Any]:
    """Describe what a training of these components would download, as ``weights_consent_required`` does.

    The pair is one entry: the components and variants joined by `` + ``, cached only when every file
    (weights and model code) is, and the size of the files still missing (all the weights once all is cached).
    A licence for non-commercial use only adds ``non_commercial`` and ``licence_url``.

    Args:
        root: the workspace.
        parts: ``(component, variant)`` pairs with weights.

    Returns:
        ``{component, variant, cached, bytes, licence}`` and, when it applies, the non-commercial terms.
    """
    refusal = consent_error(root, parts, missing_weights(root, parts))
    if refusal is not None:
        found = {key: value for key, value in refusal.params.items() if key != "mb"}
        return {**found, "cached": False}
    licences = list(dict.fromkeys(item.weights.licence for _, item in parts if item.weights))
    return {
        "component": " + ".join(component.id for component, _ in parts),
        "variant": " + ".join(item.id for _, item in parts),
        "cached": True,
        "bytes": sum(item.weights.bytes for _, item in parts if item.weights),
        "licence": ", ".join(licences),
    }


def family_out(
    family: Family,
    devices: DeviceProbe,
    variants: list[dict[str, Any]],
    removable: frozenset[str] = frozenset(),
) -> FamilyOut:
    """Describe a family with its availability.

    Args:
        family: the family.
        devices: the device probe.
        variants: the variants, each with its weights state (see ``_variants``).
        removable: the extras the interface can remove (those the managed environment recorded).

    Returns:
        The response model.
    """
    found = availability(family, devices.get())
    defaults = {
        kind: {
            "variant": next(
                (item["id"] for item in family.variants if kind in item.get("default_for", [])),
                family.variants[0]["id"],
            ),
            "params": resolve_params(family, {}, kind),
        }
        for kind in DEVICE_KINDS
    }
    return FamilyOut(
        id=family.id,
        version=family.version,
        functionality=family.functionality,
        approach=family.approach,
        name=family.name,
        summary=family.summary,
        maturity=family.maturity,
        extra=family.extra,
        requires=list(family.requires),
        licence=family.licence,
        devices=family.devices,
        needs=family.needs,
        produces=list(family.produces),
        operations=family.operations,
        variants=variants,
        params=family.params,
        status=found.status,
        missing=list(found.missing),
        usable_devices=list(found.devices),
        recommended_device=found.recommended_device,
        defaults=defaults,
        group=family.group,
        recommended_for=list(family.recommended_for),
        provides_scores=family.provides_scores,
        can_install=found.status == NEEDS_EXTRA and can_install(family),
        can_remove=found.status != NEEDS_EXTRA and family.extra in removable,
    )


@router.get("/devices")
def list_devices(devices: DevicesDep, scheduler: SchedulerDep, refresh: bool = False) -> DevicesOut:
    """Tell which Python runs the workers and which devices it can use.

    The first call runs the probe in the ML Python (seconds when torch is installed); later calls use the
    cached answer until ``refresh=true``. A probe that fails still lists the CPU, with the error.

    Args:
        devices: the device probe.
        scheduler: the job queue (for its lanes).
        refresh: run the probe again (after installing packages or a driver).

    Returns:
        The ML Python, the devices best first, the device ``auto`` means and the lanes running now.
    """
    probe = devices.get(refresh)
    return DevicesOut(
        ml_python=MlPythonOut(
            path=probe.python,
            ok=probe.ok,
            python=probe.python_version,
            torch=probe.torch,
            torch_error=probe.torch_error,
            error_code=probe.error_code,
            error_params=probe.error_params,
        ),
        devices=[DeviceOut(**vars(device), short_name=short_name(device)) for device in probe.devices],
        auto=best_device(probe),
        lanes=scheduler.lanes(),
    )


def _variants(family: Family, root: Path, components: Components) -> list[dict[str, Any]]:
    """Describe the variants of a family, each with the state of its weights (see ``variant_weights``).

    Args:
        family: the family.
        root: the workspace, where the weights are kept.
        components: the component catalogue.

    Returns:
        The variants as the manifest gives them, each with a ``weights`` entry (None when it has none).
    """
    backbone = family.components[0] if family.components else None
    return [
        {**item, "weights": variant_weights(root, components, item, backbone)} for item in family.variants
    ]


@router.get("/families")
def list_families(
    request: Request,
    families: FamiliesDep,
    devices: DevicesDep,
    projects: ProjectsDep,
    components: ComponentsDep,
    functionality: Annotated[str | None, Query()] = None,
) -> FamiliesOut:
    """List the model families with their status and their parameters schema.

    Args:
        request: the request (its app knows whether the screens offer the test families).
        families: the catalogue.
        devices: the device probe.
        projects: the projects (for the workspace, where the weights are kept).
        components: the component catalogue.
        functionality: only the families of this functionality (``classification``, ``detection``...).

    Returns:
        The families sorted by id (the test ones included), the damaged manifests and ``test_families``:
        whether the screens offer the test families (``CONTINUOUS_LEARNING_TEST_FAMILIES``); 422
        ``invalid_request`` for an unknown functionality.

    Raises:
        InvalidRequest: if the functionality is unknown.
    """
    if functionality is not None and functionality not in PREFIXES:
        raise InvalidRequest("functionality")
    root = projects.workspace.root
    removable = removable_extras(request.app.state.settings.ml_python, root, devices.python)
    kept = WEIGHTS_STATES.read(root, components)
    describe = partial(_variants, root=root, components=components)
    return FamiliesOut(
        families=[
            family_out(family, devices, family_variants(kept, family, describe), removable)
            for family in families.select(functionality)
        ],
        damaged=[DamagedFamilyOut(**vars(item)) for item in families.damaged],
        test_families=request.app.state.settings.test_families,
    )


@router.post("/ml/install-extra", status_code=ACCEPTED)
def install_standalone_extra(body: InstallExtraIn, scheduler: SchedulerDep, devices: DevicesDep) -> JobOut:
    """Queue the installation of an extra no family names: ``umap`` (the map layout) or ``onnx`` (the export).

    It is the same job as ``POST /api/ml/install`` (``ml_install_extra``), with the same consent, the same
    refusal while an ML job runs and the same probe afterwards; only the list of extras is another one
    (``ml/catalog/extras.py``).

    Args:
        body: the extra and ``consent`` (true after the person agreed to what is installed).
        scheduler: the job queue.
        devices: the device probe.

    Returns:
        202 with the queued ``ml_install_extra`` job (the one already waiting or running for the same extra);
        409 ``install_consent_required`` or ``ml_env_busy``, 422 ``invalid_request`` for an extra that is not
        in the list, 503 ``ml_python_unavailable``.

    Raises:
        InvalidRequest: if the extra is not one the interface installs on its own.
    """
    extra = STANDALONE_EXTRAS.get(body.extra)
    if extra is None:
        raise InvalidRequest("extra")
    return job_out(submit_install(scheduler, devices, extra, body.consent))


@router.post("/ml/install", status_code=ACCEPTED)
def install_extra(
    body: InstallIn, scheduler: SchedulerDep, families: FamiliesDep, devices: DevicesDep
) -> JobOut:
    """Queue the installation of the extra a family needs in the ML Python.

    The request is refused while any ML job is waiting or running; when the job ends the device
    probe has run again and the family can be chosen without restarting the application.

    Args:
        body: the family and ``consent`` (true after the person agreed to what is installed).
        scheduler: the job queue.
        families: the catalogue.
        devices: the device probe.

    Returns:
        202 with the queued ``ml_install_extra`` job (the one already waiting or running for the same extra,
        if there is one); 404 ``family_not_found``, 409 ``install_consent_required`` or
        ``extra_install_unavailable`` (the interface then shows the command) or ``ml_env_busy`` (another ML
        job is waiting or running), 422 ``invalid_request`` when the family is not ``needs_extra``, 503
        ``ml_python_unavailable``.

    Raises:
        InvalidRequest: if the family does not need an extra.
    """
    family = families.get(body.family)
    if availability(family, devices.get()).status != NEEDS_EXTRA:
        raise InvalidRequest("family")
    return job_out(submit_install(scheduler, devices, family, body.consent))
