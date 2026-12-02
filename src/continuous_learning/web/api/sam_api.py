"""Routes of SAM 2.1: what is installed and cached, and the job that encodes the images of a project.

There is no screen for the consent yet: the API gives everything one needs. ``GET /api/ml/sam`` lists the
variants with the state of their weights (size, licence, repository, where they are kept) and of the
embedding cache; ``POST /api/projects/{id}/ml/sam/encode`` answers 409 ``weights_consent_required`` (with
``bytes``, ``mb`` and ``licence``) until the body says ``consent: true``.
"""

from typing import Annotated

from fastapi import APIRouter, Query
from pydantic import BaseModel

from continuous_learning.core.errors import InvalidRequest
from continuous_learning.ml.devices import AUTO
from continuous_learning.ml.sam import DEFAULT_COMPONENT, submit_encode
from continuous_learning.ml.sam_cache import DEFAULT_PRECISION, PRECISIONS, SamCache
from continuous_learning.ml.weights import is_cached, weights_path
from continuous_learning.web.api.images_api import ImagesDep
from continuous_learning.web.api.jobs_api import JobOut, SchedulerDep, job_out
from continuous_learning.web.api.ml_api import ComponentsDep, DevicesDep, ProjectsDep

router = APIRouter(prefix="/api")
ACCEPTED = 202


class SamEncodeIn(BaseModel):
    """Body of ``POST /api/projects/{id}/ml/sam/encode``; everything has a default.

    ``consent`` must be true when the weights are not on this computer yet.
    """

    variant: str | None = None
    device: str = AUTO
    precision: str = DEFAULT_PRECISION
    consent: bool = False


class SamVariantOut(BaseModel):
    """A variant of SAM 2.1 and its weights."""

    id: str
    label: str
    params_m: float
    cached: bool
    bytes: int
    licence: str
    repo: str
    revision: str
    location: str
    embeddings: int
    embeddings_bytes: int


class SamOut(BaseModel):
    """Answer of ``GET /api/ml/sam``.

    ``installed`` is whether the ML Python has the modules of the component; ``install`` is the command that
    adds them when it has not.
    """

    component: str
    licence: dict[str, str | bool]
    installed: bool
    missing: list[str]
    install: str
    ml_python_ok: bool
    cache_bytes: int
    variants: list[SamVariantOut]


@router.get("/ml/sam")
def sam_state(
    projects: ProjectsDep,
    components: ComponentsDep,
    devices: DevicesDep,
    precision: Annotated[str, Query()] = DEFAULT_PRECISION,
) -> SamOut:
    """Tell what SAM 2.1 needs on this computer: the install state, the weights and the embedding cache.

    Args:
        projects: the projects (for the workspace, where the weights and the cache are kept).
        components: the component catalogue.
        devices: the device probe.
        precision: the precision of the embeddings counted in the cache (``f16`` or ``f32``).

    Returns:
        The component, its licence, whether the ML Python has what it needs and the install command, and each
        variant with the state of its weights and the embeddings it has in the cache.

    Raises:
        InvalidRequest: if the precision is unknown.
    """
    if precision not in PRECISIONS:
        raise InvalidRequest("precision")
    component = components.get(DEFAULT_COMPONENT)
    probe = devices.get()
    missing = probe.missing(component.requires)
    root = projects.workspace.root
    variants = []
    cache_bytes = 0
    for variant in component.variants:
        cache = SamCache(root, component.id, variant.id, precision)
        stats = cache.stats()
        cache_bytes = stats.total_bytes
        weights = variant.weights
        path = weights_path(root, component, variant)
        variants.append(
            SamVariantOut(
                id=variant.id,
                label=variant.label,
                params_m=variant.params_m,
                cached=is_cached(root, component, variant),
                bytes=weights.bytes if weights else 0,
                licence=weights.licence if weights else "",
                repo=weights.repo if weights else "",
                revision=weights.revision if weights else "",
                location=str(path) if path else "",
                embeddings=stats.files,
                embeddings_bytes=stats.bytes,
            )
        )
    return SamOut(
        component=component.id,
        licence={key: value for key, value in component.licence.items() if isinstance(value, (str, bool))},
        installed=probe.ok and not missing,
        missing=missing,
        install=f'pip install "continuous-learning[{component.extra}]"',
        ml_python_ok=probe.ok,
        cache_bytes=cache_bytes,
        variants=variants,
    )


@router.post("/projects/{project_id}/ml/sam/encode", status_code=ACCEPTED)
def sam_encode(
    project_id: str,
    body: SamEncodeIn,
    scheduler: SchedulerDep,
    images: ImagesDep,
    components: ComponentsDep,
    devices: DevicesDep,
) -> JobOut:
    """Queue the encoding of the images of a project that are not in the embedding cache yet.

    Args:
        project_id: the project.
        body: variant, device, precision and the consent to download the weights.
        scheduler: the job queue.
        images: the image store.
        components: the component catalogue.
        devices: the device probe.

    Returns:
        202 with the queued job (poll ``/api/jobs/{id}``); 404 ``project_not_found`` or
        ``component_not_found``, 409 ``weights_consent_required``, ``component_not_installed`` (with the
        ``sam`` extra) or ``device_unavailable``, 422 ``invalid_request`` (precision), 503
        ``ml_python_unavailable``.

    Raises:
        InvalidRequest: if the precision is unknown.
    """
    if body.precision not in PRECISIONS:
        raise InvalidRequest("precision")
    job = submit_encode(
        scheduler,
        images,
        components,
        devices,
        project_id,
        DEFAULT_COMPONENT,
        body.variant,
        body.device,
        body.consent,
        body.precision,
    )
    return job_out(job)
