"""Routes of the caches of the workspace: see what they hold, clear what can be rebuilt.

``GET /api/storage`` says which caches hold something, how many files and where each folder is, with each
weights file (in use or not, its revision and the versions that need it) and the embeddings of each project;
``POST /api/storage/{kind}/clear`` clears one kind of an allowlist (``ml/core/caches.py``): the weights no
version uses, the package cache of the installs, the caches of the hubs and of torch, the embeddings (all, or
those of one ``project``), the thumbnails, the run folders the jobs left and the trash of deleted projects
(with the store files no project lists), and answers the kind and the bytes it freed. Clearing is refused with
409 ``cache_busy`` while a job is queued or running. Labels, images, versions and projects are never touched.
``POST /api/storage/weights/verify`` hashes the downloaded weights again and deletes the damaged ones.
``GET/PUT /api/storage/settings`` read and change the setting that clears the weights no version needs after
each learning (``core/app_settings.py``, ``ml/core/auto_clear.py``), the learning pace and the time limit of
a job.
"""

from typing import Annotated, Literal

from fastapi import APIRouter, Query, Request
from pydantic import BaseModel, Field

from continuous_learning.core.app_settings import MAX_JOB_MINUTES, AppSettings
from continuous_learning.ml.core import caches, cleanup
from continuous_learning.web.api.deps import (
    ComponentsDep,
    FamiliesDep,
    ImagesDep,
    SchedulerDep,
    workspace_root,
)
from continuous_learning.web.api.schemas import Strict

router = APIRouter(prefix="/api/storage")


class StorageSettingsIn(Strict):
    """Body of ``PUT /api/storage/settings``."""

    clear_weights_after_learning: bool | None = None
    learning_pace: Literal["balanced", "fastest"] | None = None
    job_max_minutes: int | None = Field(default=None, ge=0, le=MAX_JOB_MINUTES)


class StorageSettingsOut(BaseModel):
    """The settings of the caches, the learning pace and the time limit of a job (0: no limit)."""

    clear_weights_after_learning: bool
    learning_pace: Literal["balanced", "fastest"]
    job_max_minutes: int


class VersionNeedOut(BaseModel):
    """A version that needs a weights file."""

    project: str
    project_name: str
    type: str | None
    number: int | None


class WeightsFileOut(BaseModel):
    """One downloaded weights file: its network, model name, size, whether it is in use and by what."""

    name: str
    network: str
    label: dict[str, str] | None
    bytes: int
    used: bool
    revision: str | None
    versions: list[VersionNeedOut]
    tool: bool


class StorageWeightsOut(BaseModel):
    """The weights cache: how many files are used or not, each file, and the bytes of each side."""

    used: int
    unused: int
    files: list[WeightsFileOut]
    used_bytes: int
    unused_bytes: int


class ProjectVectorsOut(BaseModel):
    """The vectors of the images of one project in the embeddings cache."""

    id: str
    name: str
    vectors: int
    bytes: int


class StorageEmbeddingsOut(BaseModel):
    """The embeddings cache: its bytes, its vectors and the part of each project."""

    bytes: int
    vectors: int
    projects: list[ProjectVectorsOut]


class StorageOut(BaseModel):
    """Answer of ``GET /api/storage`` (``caches.report``)."""

    busy: str | None
    weights: StorageWeightsOut
    embeddings: StorageEmbeddingsOut
    caches: dict[str, bool]
    files: dict[str, int]
    paths: dict[str, list[str]]


class VerifyOut(BaseModel):
    """Answer of ``POST /api/storage/weights/verify``: the files hashed and the damaged ones deleted."""

    checked: int
    damaged: int


class CacheClearOut(BaseModel):
    """Answer of ``POST /api/storage/{kind}/clear``: the kind and the bytes it freed."""

    kind: str
    bytes: int


@router.get("/settings")
def storage_settings(request: Request) -> StorageSettingsOut:
    """Read the settings of the caches.

    Args:
        request: the request.

    Returns:
        ``{"clear_weights_after_learning": bool, "learning_pace": "balanced" | "fastest",
        "job_max_minutes": int}`` (off, ``balanced`` and 0, no limit, by default).
    """
    settings: AppSettings = request.app.state.app_settings
    return StorageSettingsOut.model_validate(settings.read())


@router.put("/settings")
def change_storage_settings(body: StorageSettingsIn, request: Request) -> StorageSettingsOut:
    """Change the settings of the caches, the learning pace and the time limit of a job.

    A value left out stays as it is.

    Args:
        body: the new values.
        request: the request.

    Returns:
        The settings after the change.
    """
    settings: AppSettings = request.app.state.app_settings
    changed = settings.update(body.clear_weights_after_learning, body.learning_pace, body.job_max_minutes)
    return StorageSettingsOut.model_validate(changed)


@router.get("")
def storage_report(
    request: Request,
    scheduler: SchedulerDep,
    images: ImagesDep,
    families: FamiliesDep,
    components: ComponentsDep,
) -> StorageOut:
    """Say what the caches hold, how many files, and where their folders are.

    Args:
        request: the request.
        scheduler: the job queue.
        images: the image store.
        families: the family catalogue.
        components: the component catalogue (the revision of each weights file).

    Returns:
        ``busy``, ``weights`` (``used`` and ``unused``: how many files, and each file with its bytes),
        ``embeddings`` (``bytes``, ``vectors`` and ``projects``), ``caches`` (whether each kind has
        content), ``files`` (how many files each kind holds) and ``paths`` (the folders of each kind and of
        the trash), from ``caches.report``.
    """
    return StorageOut.model_validate(
        caches.report(scheduler, workspace_root(request), images, families, components)
    )


@router.get("/weights")
def storage_weights(
    request: Request, images: ImagesDep, families: FamiliesDep, components: ComponentsDep
) -> StorageWeightsOut:
    """Say which downloaded weights files exist and which version uses each (the ``weights`` of the report).

    Args:
        request: the request.
        images: the image store.
        families: the family catalogue.
        components: the component catalogue (the revision of each weights file).

    Returns:
        The same ``weights`` as ``GET /api/storage``, without the folders and embeddings the report counts.
    """
    return StorageWeightsOut.model_validate(
        caches.weights_report(workspace_root(request), images, families, components)
    )


@router.post("/weights/verify")
def verify_weights(request: Request, scheduler: SchedulerDep, components: ComponentsDep) -> VerifyOut:
    """Hash the downloaded weights again and delete the ones that are not the pinned file.

    Args:
        request: the request.
        scheduler: the job queue.
        components: the component catalogue.

    Returns:
        ``{"checked", "damaged"}`` (``cleanup.verify_weights``); 409 ``cache_busy`` while a job runs.
    """
    return VerifyOut.model_validate(cleanup.verify_weights(scheduler, workspace_root(request), components))


@router.post("/{kind}/clear")
def clear_cache(
    kind: Literal["weights", "pip", "hub", "embeddings", "thumbs", "runs", "trash"],
    request: Request,
    scheduler: SchedulerDep,
    images: ImagesDep,
    families: FamiliesDep,
    project: Annotated[str | None, Query(min_length=1, max_length=64)] = None,
) -> CacheClearOut:
    """Clear one cache of the allowlist, or the embeddings of one project.

    Args:
        kind: the cache.
        request: the request.
        scheduler: the job queue.
        images: the image store.
        families: the family catalogue.
        project: only with ``embeddings``: the project whose images lose their vectors.

    Returns:
        ``{"kind": kind, "bytes": freed}``; 404 ``project_not_found``; 409 ``cache_busy`` or
        ``cache_not_clearable`` (a folder is a link); 422 for a kind that is not in the allowlist or a
        ``project`` with another kind.
    """
    return CacheClearOut.model_validate(
        caches.clear(scheduler, workspace_root(request), images, families, kind, project)
    )
