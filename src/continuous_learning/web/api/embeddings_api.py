"""Routes of the embeddings of a project: queue the embed job, read the cache counts and the groups."""

from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query, Request
from pydantic import BaseModel

from continuous_learning.core.errors import InvalidRequest
from continuous_learning.data.images import Images
from continuous_learning.ml.components import Components
from continuous_learning.ml.devices import AUTO, resolve_device
from continuous_learning.ml.embed import DEFAULT_COMPONENT, choose_extractor, submit_embed
from continuous_learning.ml.embeddings import EmbeddingStore
from continuous_learning.ml.groups import DEFAULT_THRESHOLD, MAX_THRESHOLD, MIN_THRESHOLD, load_groups
from continuous_learning.ml.weights import is_cached
from continuous_learning.web.api.images_api import ImagesDep
from continuous_learning.web.api.jobs_api import JobOut, SchedulerDep, job_out
from continuous_learning.web.api.ml_api import DevicesDep

router = APIRouter(prefix="/api")
ACCEPTED = 202


class EmbedIn(BaseModel):
    """Body of ``POST /api/projects/{id}/ml/embed``; everything has a default.

    ``consent`` must be true when the weights are not on this computer yet: the answer is then 409
    ``weights_consent_required`` with the size (``bytes``, ``mb``) and the licence to show before asking.
    """

    component: str = DEFAULT_COMPONENT
    variant: str | None = None
    device: str = AUTO
    size: int | None = None
    consent: bool = False
    threshold: float = DEFAULT_THRESHOLD


class WeightsOut(BaseModel):
    """The weights of the chosen variant: whether they are here, and what a download would be."""

    cached: bool
    bytes: int | None
    licence: str | None
    repo: str | None
    revision: str | None
    sha256: str | None


class EmbeddingsOut(BaseModel):
    """Answer of ``GET /api/projects/{id}/ml/embeddings``.

    ``bytes_on_disk`` is the size of the workspace cache of this extractor (shared by every project).
    """

    component: str
    variant: str
    label: str
    device: str
    size: int
    extractor_fp: str
    dim: int
    images: int
    embedded: int
    missing: int
    bytes_on_disk: int
    weights: WeightsOut
    groups: dict[str, Any] | None


class GroupsOut(BaseModel):
    """Answer of ``GET /api/projects/{id}/ml/groups``: the counts and the group id of each image."""

    computed: bool
    summary: dict[str, Any]
    by_image: dict[str, str]


def get_components(request: Request) -> Components:
    """Give the component catalogue of the app.

    Args:
        request: the request.

    Returns:
        The ``Components`` kept in the application state.
    """
    components: Components = request.app.state.components
    return components


ComponentsDep = Annotated[Components, Depends(get_components)]


def check_size(images: Images, project_id: str, size: int | None, components: Components, name: str) -> None:
    """Refuse an unknown project or a size the component does not allow.

    Args:
        images: the image store.
        project_id: the project.
        size: the size asked for.
        components: the catalogue.
        name: the component id.

    Raises:
        ProjectNotFound: if the project does not exist.
        ComponentNotFound: if the component does not exist.
        InvalidRequest: if the size is not allowed.
    """
    images.projects.get(project_id)
    try:
        components.get(name).size_of(size)
    except ValueError as error:
        raise InvalidRequest("size") from error


@router.post("/projects/{project_id}/ml/embed", status_code=ACCEPTED)
def embed(
    project_id: str,
    body: EmbedIn,
    scheduler: SchedulerDep,
    images: ImagesDep,
    components: ComponentsDep,
    devices: DevicesDep,
) -> JobOut:
    """Queue the embedding of the images of a project that are not cached yet, then the near-duplicate groups.

    Args:
        project_id: the project.
        body: component, variant, device, size, consent to download the weights and the group threshold.
        scheduler: the job queue.
        images: the image store.
        components: the component catalogue.
        devices: the device probe.

    Returns:
        202 with the queued job (poll ``/api/jobs/{id}``); 404 ``project_not_found`` or
        ``component_not_found``, 409 ``weights_consent_required``, ``component_not_installed`` or
        ``device_unavailable``, 422 ``invalid_request`` (size or threshold), 503 ``ml_python_unavailable``.

    Raises:
        InvalidRequest: if the threshold is out of range.
    """
    check_size(images, project_id, body.size, components, body.component)
    if not MIN_THRESHOLD <= body.threshold <= MAX_THRESHOLD:
        raise InvalidRequest("threshold")
    job = submit_embed(
        scheduler,
        images,
        components,
        devices,
        project_id,
        body.component,
        body.variant,
        body.device,
        body.consent,
        body.size,
        body.threshold,
    )
    return job_out(job)


@router.get("/projects/{project_id}/ml/embeddings")
def embeddings(
    project_id: str,
    images: ImagesDep,
    components: ComponentsDep,
    devices: DevicesDep,
    component: Annotated[str, Query()] = DEFAULT_COMPONENT,
    variant: Annotated[str | None, Query()] = None,
    device: Annotated[str, Query()] = AUTO,
    size: Annotated[int | None, Query()] = None,
) -> EmbeddingsOut:
    """Tell how many images of a project have an embedding for an extractor, and what is left to do.

    Args:
        project_id: the project.
        images: the image store.
        components: the component catalogue.
        devices: the device probe (the default variant follows the device).
        component: the component id.
        variant: the variant, or the default of the device.
        device: ``auto`` or a device id.
        size: the input size, or the component's default.

    Returns:
        The extractor, the counts, the size of the cache on disk, the weights (cached or the size of the
        download) and the summary of the groups when they were computed.
    """
    check_size(images, project_id, size, components, component)
    resolved = resolve_device(device, devices.get())
    extractor = choose_extractor(components.get(component), variant, resolved, size)
    root = images.projects.workspace.root
    store = EmbeddingStore(root, extractor.fingerprint)
    ids = list(images.load(project_id))
    missing = len(store.missing(ids))
    weights = extractor.variant.weights
    groups = load_groups(images.projects.path_of(project_id))
    return EmbeddingsOut(
        component=extractor.component.id,
        variant=extractor.variant.id,
        label=extractor.variant.label,
        device=resolved,
        size=extractor.size,
        extractor_fp=extractor.fingerprint,
        dim=extractor.variant.dim,
        images=len(ids),
        embedded=len(ids) - missing,
        missing=missing,
        bytes_on_disk=store.stats().bytes,
        weights=WeightsOut(
            cached=is_cached(root, extractor.component, extractor.variant),
            bytes=weights.bytes if weights else None,
            licence=weights.licence if weights else None,
            repo=weights.repo if weights else None,
            revision=weights.revision if weights else None,
            sha256=weights.sha256 if weights else None,
        ),
        groups=None if groups is None else groups.summary(),
    )


@router.get("/projects/{project_id}/ml/groups")
def groups(project_id: str, images: ImagesDep) -> GroupsOut:
    """Give the near-duplicate groups of a project (computed by the embed job).

    Args:
        project_id: the project.
        images: the image store.

    Returns:
        ``computed`` false and empty fields before the first embed job; otherwise the summary (``groups``,
        ``largest``, ``singletons``, ``in_groups``, ``threshold``, ``extractor_fp``) and the group id of each
        image (the smallest image id of its group).
    """
    images.projects.get(project_id)
    found = load_groups(images.projects.path_of(project_id))
    if found is None:
        return GroupsOut(computed=False, summary={}, by_image={})
    return GroupsOut(computed=True, summary=found.summary(), by_image=found.by_image)
