"""Routes of SAM 2.1: what is installed and cached, the encoding job, and click-to-segment.

Click-to-segment uses ``prepare``, ``decode``, ``outline`` and ``close`` (the warm worker,
``ml/segmentation/sam_helper.py``). There is
no screen for the consent yet: the API gives everything one needs. ``GET /api/ml/sam`` lists the
variants with the state of their weights (size, licence, repository, where they are kept) and of the
embedding cache; ``POST /api/projects/{id}/ml/sam/encode`` answers 409 ``weights_consent_required`` (with
``bytes``, ``mb`` and ``licence``) until the body says ``consent: true``.
"""

import base64
import binascii
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query, Request
from pydantic import BaseModel, Field

from continuous_learning.core.errors_data import ImageNotFound
from continuous_learning.core.errors_labels import InvalidRequest
from continuous_learning.core.errors_ml import SamNotPrepared
from continuous_learning.core.scheduler import Job, Scheduler
from continuous_learning.labeling.shapes.geometry import mask_to_polygons
from continuous_learning.labeling.shapes.mask_pixels import MASK_BYTES_MAX, decode_png
from continuous_learning.ml.bench import INTERACTIVE_FAMILIES, measured
from continuous_learning.ml.catalog.components import Component, Components, check_installed
from continuous_learning.ml.catalog.weights import is_cached, require_consent, weights_path
from continuous_learning.ml.envs.devices import AUTO, DeviceProbe, resolve_device
from continuous_learning.ml.segmentation.sam import (
    DEFAULT_COMPONENT,
    SAM_ENCODE,
    SamChoice,
    choose,
    submit_encode,
)
from continuous_learning.ml.segmentation.sam_cache import DEFAULT_PRECISION, PRECISIONS, SamCache
from continuous_learning.ml.segmentation.sam_helper import SamHelpers, best_index
from continuous_learning.web.api.images.images_api import ImagesDep
from continuous_learning.web.api.system.jobs_api import JobOut, SchedulerDep, job_out
from continuous_learning.web.api.system.ml_api import ComponentsDep, DevicesDep, ProjectsDep

router = APIRouter(prefix="/api")
ACCEPTED = 202
MAX_PREPARE = 4  # images prepared in one call: the one on screen and the next ones
MAX_POINTS = 64  # clicks in one prompt
INTERACTIVE_COMPONENTS = frozenset(INTERACTIVE_FAMILIES.values())
PNG_TEXT_MAX = (MASK_BYTES_MAX * 4) // 3 + 4  # base64 of the largest PNG of a mask


class SamEncodeIn(BaseModel):
    """Body of ``POST /api/projects/{id}/ml/sam/encode``; everything has a default.

    ``consent`` must be true when the weights are not downloaded yet.
    """

    component: str = DEFAULT_COMPONENT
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

    ``installed`` is whether the ML Python has the modules of the component (``missing`` lists the ones it
    lacks).
    """

    component: str
    licence: dict[str, str | bool]
    installed: bool
    missing: list[str]
    ml_python_ok: bool
    cache_bytes: int
    variants: list[SamVariantOut]


class SamEngineOut(BaseModel):
    """A network click-to-segment can run: its component, name, licence and the family that measures it."""

    component: str
    label: str
    family: str
    licence: str
    research_only: bool
    default: bool


def interactive_component(components: Components, component_id: str) -> Component:
    """Find a segmenter click-to-segment can run.

    Args:
        components: the component catalogue.
        component_id: ``sam21`` or ``mobilesam``.

    Returns:
        The component.

    Raises:
        InvalidRequest: if the component is not one of the click-to-segment networks.
    """
    if component_id not in INTERACTIVE_COMPONENTS:
        raise InvalidRequest("component")
    return components.get(component_id)


@router.get("/ml/sam/engines")
def sam_engines(components: ComponentsDep) -> list[SamEngineOut]:
    """List the networks of click-to-segment (the switch of the S tool), the default first.

    Args:
        components: the component catalogue.

    Returns:
        One entry per network with the licence of its weights, shown next to its name in the picker.
    """
    engines = []
    for family, component_id in INTERACTIVE_FAMILIES.items():
        component = components.get(component_id)
        engines.append(
            SamEngineOut(
                component=component.id,
                label=component.name.get("en", component.id),
                family=family,
                licence=str(component.licence.get("weights", "")),
                research_only=bool(component.licence.get("research_only", False)),
                default=component.id == DEFAULT_COMPONENT,
            )
        )
    return engines


@router.get("/ml/sam")
def sam_state(
    projects: ProjectsDep,
    components: ComponentsDep,
    devices: DevicesDep,
    precision: Annotated[str, Query()] = DEFAULT_PRECISION,
    component_id: Annotated[str, Query(alias="component")] = DEFAULT_COMPONENT,
) -> SamOut:
    """Tell what SAM 2.1 needs: the install state, the weights and the embedding cache.

    Args:
        projects: the projects (for the workspace, where the weights and the cache are kept).
        components: the component catalogue.
        devices: the device probe.
        precision: the precision of the embeddings counted in the cache (``f16`` or ``f32``).
        component_id: the segmenter (``sam21`` or ``mobilesam``).

    Returns:
        The component, its licence, whether the ML Python has what it needs, and each
        variant with the state of its weights and the embeddings it has in the cache.

    Raises:
        InvalidRequest: if the precision is unknown or the component is not a click-to-segment network.
    """
    if precision not in PRECISIONS:
        raise InvalidRequest("precision")
    component = interactive_component(components, component_id)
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
        InvalidRequest: if the precision is unknown or the component is not a click-to-segment network.
    """
    if body.precision not in PRECISIONS:
        raise InvalidRequest("precision")
    interactive_component(components, body.component)
    job = submit_encode(
        scheduler,
        images,
        components,
        devices,
        project_id,
        body.component,
        body.variant,
        body.device,
        body.consent,
        body.precision,
    )
    return job_out(job)


def get_sam_helpers(request: Request) -> SamHelpers:
    """Give the warm workers of click-to-segment.

    Args:
        request: the request.

    Returns:
        The registry the server made at start.
    """
    helpers: SamHelpers = request.app.state.sam_helpers
    return helpers


SamHelpersDep = Annotated[SamHelpers, Depends(get_sam_helpers)]


class SamPrepareIn(BaseModel):
    """Body of ``POST /api/projects/{id}/ml/sam/prepare``: the image on screen first, then the next one."""

    image_ids: list[str] = Field(min_length=1, max_length=MAX_PREPARE)
    component: str = DEFAULT_COMPONENT
    device: str = AUTO
    consent: bool = False


class SamPrepareOut(BaseModel):
    """Answer of ``prepare``.

    ``ready`` tells, per image, whether its embedding is cached; ``job`` is the encoding that computes the
    others (None when all are ready). ``encode_seconds`` is the encoder time per image ``bench`` measured for
    this variant and device, None before it was measured.
    """

    ready: dict[str, bool]
    job: JobOut | None
    variant: str
    encode_seconds: float | None


class SamDecodeIn(BaseModel):
    """Body of ``POST /api/projects/{id}/ml/sam/decode``; coordinates are relative to the image (0 to 1).

    ``points`` is ``[[x, y, label]]`` (label 1 adds, 0 removes); ``box`` is ``[x0, y0, x1, y1]``;
    ``multimask`` None gives three candidates for one or two prompts and one after.
    """

    image_id: str
    points: list[tuple[float, float, int]] = Field(default_factory=list, max_length=MAX_POINTS)
    box: tuple[float, float, float, float] | None = None
    component: str = DEFAULT_COMPONENT
    device: str = AUTO
    multimask: bool | None = None


class SamCandidateOut(BaseModel):
    """One mask the decoder proposes.

    A PNG in base64 at the size of the image, its share of the image and the IoU the network predicts for it
    (None when the network gave none).
    """

    png: str
    area: float
    iou_pred: float | None


class SamDecodeOut(BaseModel):
    """Answer of ``decode``.

    The candidates from the smallest to the largest, and ``best``, the index of the highest predicted IoU
    (None when one has no ``iou_pred``: the screen then marks none).
    """

    candidates: list[SamCandidateOut]
    best: int | None


class SamOutlineIn(BaseModel):
    """Body of ``POST /api/projects/{id}/ml/sam/outline``: a candidate mask.

    ``png`` is a PNG in base64 at the size of the image.
    """

    image_id: str
    png: str = Field(max_length=PNG_TEXT_MAX)


class SamOutlinePolygon(BaseModel):
    """A part of a candidate mask: the outer ring and its holes, relative to the image."""

    points: list[list[float]]
    holes: list[list[list[float]]]


class SamOutlineOut(BaseModel):
    """Answer of ``outline``: one polygon per part, largest first, following the edges of the pixels."""

    polygons: list[SamOutlinePolygon]


class SamCloseOut(BaseModel):
    """Answer of ``POST /api/ml/sam/close``: how many warm workers were running."""

    stopped: int


def interactive_choice(
    components: Components, devices: DeviceProbe, device: str, component_id: str = DEFAULT_COMPONENT
) -> tuple[SamChoice, str, Path]:
    """Choose the network of click-to-segment for a device.

    Args:
        components: the component catalogue.
        devices: the device probe.
        device: ``auto`` or a device id.
        component_id: the network (``sam21`` or ``mobilesam``).

    Returns:
        The choice (the default variant of the device, half precision), the resolved device and the ML Python.

    Raises:
        InvalidRequest: if the component is not a click-to-segment network.
        DeviceUnavailable: if the device was not detected.
        MlPythonUnavailable: if the ML Python does not answer.
        ComponentNotInstalled: if the ML Python lacks a module (the answer names the ``sam`` extra).
    """
    component = interactive_component(components, component_id)
    probe = devices.get()
    resolved = resolve_device(device, probe)
    check_installed(component, probe)
    return choose(component, None, resolved), resolved, devices.python


def family_of(component_id: str) -> str:
    """Give the click-to-segment family that runs a component (the key its bench result is recorded under).

    Args:
        component_id: ``sam21`` or ``mobilesam``.

    Returns:
        The family id (``int-sam21``, ``int-mobilesam``).
    """
    return next(family for family, found in INTERACTIVE_FAMILIES.items() if found == component_id)


def covering_job(
    scheduler: Scheduler, project_id: str, choice: SamChoice, device: str, missing: list[str]
) -> Job | None:
    """Find an encoding still queued or running that computes all the missing images.

    Args:
        scheduler: the job queue.
        project_id: the project.
        choice: the network.
        device: the device.
        missing: the images without an embedding.

    Returns:
        The job, or None.
    """
    found = scheduler.find_active(
        SAM_ENCODE,
        project_id,
        {
            "component": choice.component.id,
            "variant": choice.variant.id,
            "device": device,
            "precision": choice.precision,
        },
    )
    if found is None:
        return None
    covered = found.params.get("images")
    return found if covered is None or set(missing) <= set(str(covered).split(",")) else None


@router.post("/projects/{project_id}/ml/sam/prepare")
def sam_prepare(
    project_id: str,
    body: SamPrepareIn,
    scheduler: SchedulerDep,
    images: ImagesDep,
    components: ComponentsDep,
    devices: DevicesDep,
    helpers: SamHelpersDep,
) -> SamPrepareOut:
    """Get images ready for click-to-segment: queue the encoding of those not in the cache yet.

    The screen calls it again while it waits: an encoding already queued or running for the images is
    followed, never queued twice. The encoder runs as a job on the lane of its device.

    Args:
        project_id: the project.
        body: the images (the one on screen first), the device and the consent to download the weights.
        scheduler: the job queue.
        images: the image store.
        components: the component catalogue.
        devices: the device probe.
        helpers: the warm workers (for the test knobs).

    Returns:
        Whether each image is ready, the encoding job, the variant and the measured encoder time; 404
        ``project_not_found``, 409 ``weights_consent_required`` or ``component_not_installed``, 503
        ``ml_python_unavailable``.
    """
    images.projects.get(project_id)
    choice, device, _ = interactive_choice(components, devices, body.device, body.component)
    root = scheduler.workspace.root
    require_consent(root, choice.component, choice.variant, body.consent)
    cache = SamCache(root, choice.component.id, choice.variant.id, choice.precision)
    ready = {image_id: cache.has(image_id) for image_id in body.image_ids}
    missing = [image_id for image_id, done in ready.items() if not done]
    job = None
    if missing:
        job = covering_job(scheduler, project_id, choice, device, missing) or submit_encode(
            scheduler,
            images,
            components,
            devices,
            project_id,
            choice.component.id,
            choice.variant.id,
            device,
            body.consent,
            choice.precision,
            test=helpers.test,
            image_ids=missing,
        )
    bench = measured(root, f"{family_of(choice.component.id)}:{choice.variant.id}:{device}") or {}
    seconds = bench.get("encode_seconds")
    return SamPrepareOut(
        ready=ready,
        job=None if job is None else job_out(job),
        variant=choice.variant.id,
        encode_seconds=float(seconds) if isinstance(seconds, (int, float)) else None,
    )


@router.post("/projects/{project_id}/ml/sam/decode")
def sam_decode(
    project_id: str,
    body: SamDecodeIn,
    images: ImagesDep,
    components: ComponentsDep,
    devices: DevicesDep,
    helpers: SamHelpersDep,
) -> SamDecodeOut:
    """Turn the clicks and the box of click-to-segment into masks, in the warm worker.

    Nothing is saved: the masks are suggestions until the person accepts one, and the screen saves it as a
    label of the person.

    Args:
        project_id: the project.
        body: the image, the prompts (relative coordinates), the device and ``multimask``.
        images: the image store.
        components: the component catalogue.
        devices: the device probe.
        helpers: the warm workers.

    Returns:
        The candidates, smallest first, and the best guess; 404 ``image_not_found``, 409 ``sam_not_prepared``
        (the embedding is not computed yet) or ``weights_consent_required``, 422 ``invalid_request`` or
        ``sam_decode_failed``.

    Raises:
        ImageNotFound: if the image is not in the project.
        InvalidRequest: if there is no prompt or a coordinate or label is out of range.
        SamNotPrepared: if the embedding of the image is not cached.
    """
    record = images.load(project_id).get(body.image_id)
    if record is None:
        raise ImageNotFound(body.image_id)
    values = [value for point in body.points for value in point[:2]] + list(body.box or ())
    labels_ok = all(point[2] in (0, 1) for point in body.points)
    if (
        (not body.points and body.box is None)
        or not labels_ok
        or not all(0 <= value <= 1 for value in values)
    ):
        raise InvalidRequest("prompt")
    choice, device, python = interactive_choice(components, devices, body.device, body.component)
    root = images.projects.workspace.root
    require_consent(root, choice.component, choice.variant, False)
    cache = SamCache(root, choice.component.id, choice.variant.id, choice.precision)
    if not cache.has(body.image_id):
        raise SamNotPrepared(body.image_id)
    width, height = record.width, record.height
    prompt: dict[str, Any] = {"points": [[x * width, y * height, label] for x, y, label in body.points]}
    if body.box is not None:
        x0, y0, x1, y1 = body.box
        prompt["box"] = [min(x0, x1) * width, min(y0, y1) * height, max(x0, x1) * width, max(y0, y1) * height]
    candidates = helpers.decode(
        python,
        choice,
        device,
        weights_path(root, choice.component, choice.variant),
        cache.path_of(body.image_id),
        prompt,
        body.multimask,
    )
    cache.touch(body.image_id)
    return SamDecodeOut(
        candidates=[SamCandidateOut(**item.to_json()) for item in candidates], best=best_index(candidates)
    )


@router.post("/projects/{project_id}/ml/sam/outline")
def sam_outline(project_id: str, body: SamOutlineIn, images: ImagesDep) -> SamOutlineOut:
    """Trace a candidate mask as polygons, so click-to-segment can keep it as a polygon.

    Nothing is saved. The outline follows the edges of the pixels (no simplification): the screen simplifies
    it with the tolerance the person chooses.

    Args:
        project_id: the project.
        body: the image and the PNG of the candidate.
        images: the image store.

    Returns:
        The polygons of the mask; 404 ``image_not_found``, 422 ``invalid_request`` or ``mask_invalid``
        when the PNG cannot be read.

    Raises:
        ImageNotFound: if the image is not in the project.
        InvalidRequest: if the PNG is not valid base64.
    """
    record = images.load(project_id).get(body.image_id)
    if record is None:
        raise ImageNotFound(body.image_id)
    try:
        data = base64.b64decode(body.png, validate=True)
    except (binascii.Error, ValueError) as error:
        raise InvalidRequest("png") from error
    mask = decode_png(data, record.width, record.height)
    polygons = mask_to_polygons(mask, 0.0) if mask.any() else []
    return SamOutlineOut(
        polygons=[
            SamOutlinePolygon(
                points=[list(point) for point in polygon.points],
                holes=[[list(point) for point in ring] for ring in polygon.holes],
            )
            for polygon in polygons
        ]
    )


@router.post("/ml/sam/close")
def sam_close(helpers: SamHelpersDep) -> SamCloseOut:
    """Stop the warm workers of click-to-segment (the annotation view closed).

    Args:
        helpers: the warm workers.

    Returns:
        How many were running.
    """
    return SamCloseOut(stopped=helpers.close())
