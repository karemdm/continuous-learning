"""Routes of the image search by text (Data and Label): the backbones that can do it, and the ranked images.

``GET /api/projects/{id}/search/text/options`` lists the image-text backbones (SigLIP 2, Perception Encoder
Core, TIPS) with how many images of the project each has embedded and what a first search would download.
``GET /api/projects/{id}/search/text`` ranks the images for a text when everything is ready, else says why
(``no_images``, ``not_embedded``, ``text_not_encoded``). ``POST`` does the same and, when something is
missing, queues the ``text_search`` job that embeds the missing images and encodes the text, once; the answer
then carries the job to follow, and the ranking is read again when it ends. No language model is used: the
text is compared with the images by the cosine of the vectors of one network.
"""

from typing import Annotated, Any

from fastapi import APIRouter, Query
from pydantic import BaseModel, Field

from continuous_learning.core.errors_labels import InvalidRequest
from continuous_learning.data.media.images import Images
from continuous_learning.ml.catalog.components import Components
from continuous_learning.ml.envs.devices import AUTO, DeviceProbe, resolve_device
from continuous_learning.ml.search.text_job import submit_text_search
from continuous_learning.ml.search.text_report import (
    DEFAULT_LIMIT,
    NO_IMAGES,
    Backbone,
    choose_backbone,
    search,
    search_options,
)
from continuous_learning.ml.search.towers import default_towers
from continuous_learning.web.api.deps import ComponentsDep, DevicesDep, ImagesDep, SchedulerDep
from continuous_learning.web.api.projects.projects_api import Strict
from continuous_learning.web.api.system.jobs_api import JobOut, job_out

router = APIRouter(prefix="/api")
QUERY_MAX = 200
LIMIT_MAX = 1000


class TextSearchIn(Strict):
    """Body of ``POST .../search/text``: the text, the backbone (default when not given) and consent."""

    query: str = Field(max_length=QUERY_MAX)
    component: str | None = None
    variant: str | None = None
    device: str = AUTO
    consent: bool = False
    limit: int = Field(default=DEFAULT_LIMIT, ge=1, le=LIMIT_MAX)


class SearchOptionsOut(BaseModel):
    """Answer of ``GET .../search/text/options``: the default backbone and, per backbone, how far it is."""

    default: str | None
    options: list[dict[str, Any]]


class ScoreOut(BaseModel):
    """An image ranked for a text, with its score."""

    id: str
    score: float


class TextSearchOut(BaseModel):
    """Answer of ``GET .../search/text``: the images ranked for a text, or why not yet (``reason``)."""

    ready: bool
    reason: str | None
    component: str
    variant: str
    query: str
    images: int
    embedded: int
    count: int
    results: list[ScoreOut]


class TextSearchJobOut(TextSearchOut):
    """Answer of ``POST .../search/text``: as ``GET``, with the job that prepares it (None when ready)."""

    job: JobOut | None


def checked_query(query: str) -> str:
    """Refuse an empty text.

    Args:
        query: the text.

    Returns:
        The text.

    Raises:
        InvalidRequest: if it holds only spaces.
    """
    if not query.strip():
        raise InvalidRequest("query")
    return query


def chosen_component(
    images: Images, components: Components, project_id: str, component: str | None, device: str
) -> str:
    """Give the component of a search.

    Args:
        images: the image store.
        components: the catalogue.
        project_id: the project.
        component: the component asked for, or None.
        device: the device id.

    Returns:
        The component asked for, else the default of the project (the one with the most embedded images).
    """
    if component:
        return component
    default = search_options(images, components, default_towers(), project_id, device)["default"]
    return str(default)


def resolved(devices: DeviceProbe, device: str) -> str:
    """Resolve the device of a request.

    Args:
        devices: the device probe.
        device: ``auto`` or a device id.

    Returns:
        The device id.
    """
    return resolve_device(device, devices.get())


def search_backbone(
    images: Images,
    components: Components,
    devices: DeviceProbe,
    project_id: str,
    component: str | None,
    variant: str | None,
    device: str,
) -> tuple[str, str, Backbone]:
    """Resolve the device, the component and the backbone of a search.

    Args:
        images: the image store.
        components: the catalogue.
        devices: the device probe.
        project_id: the project.
        component: the component asked for (the default of the project when None).
        variant: the variant asked for (the default of the device when None).
        device: ``auto`` or a device id.

    Returns:
        The device id, the component id and the backbone.
    """
    chosen_device = resolved(devices, device)
    name = chosen_component(images, components, project_id, component, chosen_device)
    return chosen_device, name, choose_backbone(components, default_towers(), name, variant, chosen_device)


@router.get("/projects/{project_id}/search/text/options")
def text_search_options(
    project_id: str,
    images: ImagesDep,
    components: ComponentsDep,
    devices: DevicesDep,
    device: Annotated[str, Query()] = AUTO,
) -> SearchOptionsOut:
    """List the backbones that can search the images of a project by text.

    Args:
        project_id: the project.
        images: the image store.
        components: the catalogue.
        devices: the device probe.
        device: ``auto`` or a device id (it picks the default variant).

    Returns:
        ``default`` and ``options`` (see ``ml/search/text_report.py``); 404 ``project_not_found``.
    """
    images.projects.get(project_id)
    found = search_options(images, components, default_towers(), project_id, resolved(devices, device))
    return SearchOptionsOut.model_validate(found)


@router.get("/projects/{project_id}/search/text")
def text_search(
    project_id: str,
    images: ImagesDep,
    components: ComponentsDep,
    devices: DevicesDep,
    query: Annotated[str, Query(max_length=QUERY_MAX)],
    component: Annotated[str | None, Query()] = None,
    variant: Annotated[str | None, Query()] = None,
    device: Annotated[str, Query()] = AUTO,
    limit: Annotated[int, Query(ge=1, le=LIMIT_MAX)] = DEFAULT_LIMIT,
) -> TextSearchOut:
    """Rank the images of a project for a text, when everything it needs is ready.

    Args:
        project_id: the project.
        images: the image store.
        components: the catalogue.
        devices: the device probe.
        query: the text.
        component: the component (the default of the project when not given).
        variant: the variant (the default of the device when not given).
        device: ``auto`` or a device id.
        limit: how many images to give, best first.

    Returns:
        ``ready``, ``reason``, the counts and ``results`` (see ``text_report.search``); 404
        ``project_not_found`` or ``component_not_found``, 422 ``invalid_request`` (an empty text).
    """
    images.projects.get(project_id)
    checked_query(query)
    _, _, backbone = search_backbone(images, components, devices, project_id, component, variant, device)
    return TextSearchOut.model_validate(search(images, backbone, project_id, query, limit))


@router.post("/projects/{project_id}/search/text")
def start_text_search(
    project_id: str,
    body: TextSearchIn,
    images: ImagesDep,
    components: ComponentsDep,
    devices: DevicesDep,
    scheduler: SchedulerDep,
) -> TextSearchJobOut:
    """Rank the images for a text, or queue the job that prepares it (missing embeddings, the text vector).

    Args:
        project_id: the project.
        body: the text, the backbone, the device, consent to download and the limit.
        images: the image store.
        components: the catalogue.
        devices: the device probe.
        scheduler: the job queue.

    Returns:
        What ``GET`` gives, plus ``job``: None when the ranking is ready, else the queued job (poll
        ``/api/jobs/{id}``, then ask again). 404 ``project_not_found`` or ``component_not_found``, 409
        ``weights_consent_required`` (with the size and licence of what would be downloaded),
        ``component_not_installed`` or ``device_unavailable``, 422 ``invalid_request``.
    """
    images.projects.get(project_id)
    checked_query(body.query)
    chosen_device, name, backbone = search_backbone(
        images, components, devices, project_id, body.component, body.variant, body.device
    )
    answer = search(images, backbone, project_id, body.query, body.limit)
    if answer["ready"] or answer["reason"] == NO_IMAGES:
        return TextSearchJobOut.model_validate({**answer, "job": None})
    job = submit_text_search(
        scheduler,
        images,
        components,
        devices,
        default_towers(),
        project_id,
        body.query,
        name,
        backbone.extractor.variant.id,
        chosen_device,
        body.consent,
    )
    return TextSearchJobOut.model_validate({**answer, "job": job_out(job)})
