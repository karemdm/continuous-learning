"""Routes of Curation: what the app finds about the images of a project (read only, but for the health job).

``POST /api/projects/{id}/curation/map`` queues the map job and ``GET`` gives the points of the similarity
map (UMAP when installed, else PCA) in a scope: all images or one task. ``PUT
/api/projects/{id}/curation/clustering`` keeps the clustering method of the map and queues the map job. ``POST
/api/projects/{id}/curation/health`` queues the health job (one decode per image, once) and ``GET`` reads what
it found (unreadable, missing or changed files, tiny, odd shape, flat, dark, bright and blurry images) at
thresholds the caller moves. ``GET /api/projects/{id}/curation/picks`` picks diverse images to label next
(farthest-first on the stored embeddings; it works with no model). ``GET
/api/projects/{id}/curation/label-check`` lists, a page at a time, the labelled images whose class
disagrees with a confident prediction from the embeddings (classification and anomaly; a large type is checked
by a light job), and ``.../label-check/flags`` the suspects among given images.

``GET /api/projects/{id}/curation/findings`` gives the duplicate groups, the similar groups and the leaks (a
duplicate group that holds an image taught and an image kept to measure). The embeddings are grouped by the
embed job, so before the first embed the answer says ``ready: false``. Nothing here changes an image:
excluding or moving one is a person's action (``images_exclusions_api.py``).
"""

from typing import Annotated, Any, Literal

from fastapi import APIRouter, Query
from pydantic import BaseModel, ConfigDict, Field

from continuous_learning.ml.curation.clustering import K_HIGH, K_LOW, make_choice, write_choice
from continuous_learning.ml.curation.health import Thresholds
from continuous_learning.ml.curation.health_job import submit_health
from continuous_learning.ml.curation.health_report import PAGE as HEALTH_PAGE
from continuous_learning.ml.curation.health_report import PAGE_MAX as HEALTH_PAGE_MAX
from continuous_learning.ml.curation.health_report import build_health, health_flags
from continuous_learning.ml.curation.label_report import PAGE as CHECK_PAGE
from continuous_learning.ml.curation.label_report import PAGE_MAX as CHECK_PAGE_MAX
from continuous_learning.ml.curation.label_report import build_label_check, label_check_flags
from continuous_learning.ml.curation.map_job import submit_map
from continuous_learning.ml.curation.map_report import build_map
from continuous_learning.ml.curation.picks_report import build_picks
from continuous_learning.ml.curation.report import PAGE as FINDINGS_PAGE
from continuous_learning.ml.curation.report import PAGE_MAX as FINDINGS_PAGE_MAX
from continuous_learning.ml.curation.report import build_report, finding_flags
from continuous_learning.projects.project_models import default_type
from continuous_learning.web.api.deps import (
    ACCEPTED,
    DevicesDep,
    ImagesDep,
    LabelsDep,
    SchedulerDep,
    TasksDep,
)
from continuous_learning.web.api.images.images_schemas import IDS_QUERY_MAX
from continuous_learning.web.api.images.images_views import parse_ids
from continuous_learning.web.api.projects.projects_api import Strict
from continuous_learning.web.api.system.jobs_api import JobOut, job_out

router = APIRouter(prefix="/api")


class ClassRefOut(BaseModel):
    """A class by id and name."""

    id: str
    name: str


class NeighbourOut(BaseModel):
    """A taught image close to a suspect, its class name and how similar it is."""

    model_config = ConfigDict(populate_by_name=True)

    id: str
    class_name: str = Field(alias="class")
    similarity: float


class SuspectOut(BaseModel):
    """A labelled image whose class disagrees with a confident prediction from the embeddings."""

    id: str
    name: str
    task: int | None
    label: ClassRefOut
    suggested: ClassRefOut
    score: float
    shares: dict[str, float]
    neighbours: list[NeighbourOut]


class LabelCheckOut(BaseModel):
    """Answer of ``GET .../curation/label-check``."""

    supported: bool
    ready: bool
    reason: Literal["not_embedded", "not_enough", "checking"] | None
    checked: int
    stale: bool
    job: str | None
    count: int
    suspects: list[SuspectOut]


class LabelCheckFlagsOut(BaseModel):
    """Answer of ``GET .../curation/label-check/flags``."""

    flagged: dict[str, ClassRefOut]


class PickOut(BaseModel):
    """An image to label next and its distance to what is already taught."""

    id: str
    name: str
    task: int | None
    distance: float


class PicksOut(BaseModel):
    """Answer of ``GET .../curation/picks``."""

    ready: bool
    reason: str | None
    taught: int
    picks: list[PickOut]


class FindingFlagsOut(BaseModel):
    """Answer of ``GET .../curation/findings/flags``."""

    flagged: dict[str, list[Literal["leak", "duplicate"]]]


class HealthFlagsOut(BaseModel):
    """Answer of ``GET .../curation/health/flags``."""

    flagged: dict[str, list[Literal["unusable", "odd", "exposure", "blurry"]]]


class MapOut(BaseModel):
    """Answer of ``GET .../curation/map``: the points of the similarity map in a scope, as columns.

    Before the map can be drawn only the first keys come, with the ``reason``; once ``ready``, the layout,
    the clustering and one column per point attribute (``ids``, ``x``, ``y``, ``cluster``, ``role``,
    ``label``, ``task``, ``group``) and the ``clusters`` (``id``, ``size``, dominant ``class``, ``share``);
    ``count`` is the embedded images of the scope on the map and ``total`` all its images.
    """

    ready: bool
    reason: str | None
    method: str | None
    fresh: bool
    count: int
    total: int = 0
    umap: dict[str, bool]
    layout: str | None = None
    clustering: dict[str, Any] | None = None
    ids: list[str] | None = None
    x: list[float] | None = None
    y: list[float] | None = None
    cluster: list[int] | None = None
    role: list[str] | None = None
    label: list[Any] | None = None
    task: list[Any] | None = None
    group: list[Any] | None = None
    clusters: list[dict[str, Any]] | None = None


class CurationHealthOut(BaseModel):
    """Answer of ``GET .../curation/health``: the images that are unusable or odd, by issue and by tile.

    ``ids`` comes only when asked for, with a tile.
    """

    ready: bool
    measured: int
    total: int
    task: int | None
    thresholds: dict[str, int | float]
    counts: dict[str, int]
    tiles: dict[str, int]
    rows: list[dict[str, Any]]
    rows_total: int
    ids: list[str] | None = None


class FindingsOut(BaseModel):
    """Answer of ``GET .../curation/findings``: the duplicates, similar images and leaks of a scope."""

    ready: bool
    extractor_fp: str | None
    at: str | None
    threshold: float | None
    similar_ready: bool
    similar_threshold: float | None
    similar_skipped: int
    covered: int
    scope_images: int
    task: int | None
    counts: dict[str, int]
    images: dict[str, int]
    groups: list[dict[str, Any]]
    groups_total: int


@router.get("/projects/{project_id}/curation/label-check")
def curation_label_check(
    project_id: str,
    images: ImagesDep,
    labels: LabelsDep,
    tasks: TasksDep,
    scheduler: SchedulerDep,
    annotation_type: Annotated[str | None, Query(alias="type")] = None,
    task: Annotated[int | None, Query(ge=1)] = None,
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=CHECK_PAGE_MAX)] = CHECK_PAGE,
) -> LabelCheckOut:
    """Give the possible mislabels of a project (classification and anomaly), a page at a time.

    A large type whose labels changed since its last check is checked again by a job (``job``).

    Args:
        project_id: the project id.
        images: the image store.
        labels: the label store.
        tasks: the task store.
        scheduler: the job queue.
        annotation_type: the annotation type (the default type of the project when not given).
        task: count and list only the suspects of this task.
        offset: the first suspect of the page.
        limit: the suspects of the page.

    Returns:
        ``supported``, ``ready``, ``reason``, ``checked``, ``stale``, ``job``, ``count`` and the page of
        ``suspects`` (see ``ml/curation/label_report.py``); 404 ``project_not_found``, ``type_not_found`` or
        ``task_not_found``.
    """
    project = images.projects.get(project_id)
    if task is not None:
        tasks.get(project_id, task)
    kind = annotation_type or default_type(project)
    answer = build_label_check(images, labels, tasks, scheduler, project_id, kind, task, (offset, limit))
    return LabelCheckOut.model_validate(answer)


@router.get("/projects/{project_id}/curation/label-check/flags")
def curation_label_check_flags(
    project_id: str,
    images: ImagesDep,
    ids: Annotated[str, Query(max_length=IDS_QUERY_MAX)],
    annotation_type: Annotated[str | None, Query(alias="type")] = None,
) -> LabelCheckFlagsOut:
    """Give the class the label check suggests for some images (the chips of the images a screen shows).

    Args:
        project_id: the project id.
        images: the image store.
        ids: the images, a comma list of at most ``images_schemas.IDS_MAX``.
        annotation_type: the annotation type (the default type of the project when not given).

    Returns:
        ``flagged``: image id to the suggested class (``id`` and ``name``); an image that is not a suspect is
        left out. 404 ``project_not_found`` or ``type_not_found``; 422 ``invalid_request`` with more than
        ``images_schemas.IDS_MAX`` ids.
    """
    kind = annotation_type or default_type(images.projects.get(project_id))
    flagged = label_check_flags(images, project_id, kind, parse_ids(ids) or [])
    return LabelCheckFlagsOut.model_validate({"flagged": flagged})


@router.post("/projects/{project_id}/curation/map", status_code=ACCEPTED)
def start_map(project_id: str, images: ImagesDep, scheduler: SchedulerDep, devices: DevicesDep) -> JobOut:
    """Queue the map job: PCA, clusters and UMAP (PCA alone when UMAP is not installed), once per change.

    Args:
        project_id: the project id.
        images: the image store.
        scheduler: the job queue.
        devices: the device probe (it gives the ML Python).

    Returns:
        The job (202); poll ``/api/jobs/{id}``. 404 ``project_not_found``.
    """
    return job_out(submit_map(scheduler, images, devices, project_id))


@router.get("/projects/{project_id}/curation/map", response_model_exclude_unset=True)
def curation_map(
    project_id: str,
    images: ImagesDep,
    labels: LabelsDep,
    tasks: TasksDep,
    devices: DevicesDep,
    task: Annotated[int | None, Query(ge=1)] = None,
    annotation_type: Annotated[str | None, Query(alias="type")] = None,
) -> MapOut:
    """Give the points of the similarity map in a scope (all images, or one task).

    Args:
        project_id: the project id.
        images: the image store.
        labels: the label store.
        tasks: the task store.
        devices: the device probe (it says whether ``umap-learn`` is installed).
        task: only the images of this task (all when not given).
        annotation_type: the annotation type (the default type of the project when not given).

    Returns:
        ``ready``, ``reason``, ``umap`` (``installed``: the screen offers ``POST /api/ml/install-extra`` when
        not), ``method``, ``fresh``, ``count`` and the columns and ``clusters`` (see
        ``ml/curation/map_report.py``); 404 ``project_not_found``, ``type_not_found`` or ``task_not_found``.
    """
    project = images.projects.get(project_id)
    kind = annotation_type or default_type(project)
    modules = devices.get().modules
    found = build_map(
        images, labels, tasks, project_id, kind, task, bool(modules.get("umap")), bool(modules.get("sklearn"))
    )
    return MapOut.model_validate(found)


class ClusteringIn(Strict):
    """Body of ``PUT .../curation/clustering``: the method and, for ``kmeans`` and ``ward``, its k."""

    method: Literal["auto", "kmeans", "hdbscan", "ward"]
    k: int | None = Field(default=None, ge=K_LOW, le=K_HIGH)


@router.put("/projects/{project_id}/curation/clustering", status_code=ACCEPTED)
def set_clustering(
    project_id: str, body: ClusteringIn, images: ImagesDep, scheduler: SchedulerDep, devices: DevicesDep
) -> JobOut:
    """Keep the clustering method of the map and queue the map job that applies it.

    Args:
        project_id: the project id.
        body: the method and its k.
        images: the image store.
        scheduler: the job queue.
        devices: the device probe (it gives the ML Python).

    Returns:
        The map job (202); poll ``/api/jobs/{id}``. 404 ``project_not_found``. HDBSCAN and Ward fall back to
        k-means when scikit-learn is missing (the map says which method its clusters come from).
    """
    images.projects.get(project_id)
    write_choice(images.projects.path_of(project_id), make_choice(body.method, body.k))
    return job_out(submit_map(scheduler, images, devices, project_id))


@router.post("/projects/{project_id}/curation/health", status_code=ACCEPTED)
def start_health(project_id: str, images: ImagesDep, scheduler: SchedulerDep, by_app: bool = False) -> JobOut:
    """Queue the health job: one decode per image that has no measures yet (it follows a running one).

    Args:
        project_id: the project id.
        images: the image store.
        scheduler: the job queue.
        by_app: True when the page queues it by itself, not a person (Activity says so).

    Returns:
        The job (202); poll ``/api/jobs/{id}``. 404 ``project_not_found``.
    """
    return job_out(submit_health(scheduler, images, project_id, by_app))


@router.get("/projects/{project_id}/curation/health", response_model_exclude_unset=True)
def curation_health(
    project_id: str,
    images: ImagesDep,
    tasks: TasksDep,
    min_side: Annotated[int, Query(ge=1, le=100_000)] = Thresholds.min_side,
    max_aspect: Annotated[float, Query(ge=1, le=1000)] = Thresholds.max_aspect,
    min_contrast: Annotated[float, Query(ge=0, le=1)] = Thresholds.min_contrast,
    dark: Annotated[float, Query(ge=0, le=1)] = Thresholds.dark,
    bright: Annotated[float, Query(ge=0, le=1)] = Thresholds.bright,
    min_sharpness: Annotated[float, Query(ge=0, le=1_000_000)] = Thresholds.min_sharpness,
    task: Annotated[int | None, Query(ge=1)] = None,
    tile: Literal["unusable", "odd", "exposure", "blurry"] | None = None,
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=HEALTH_PAGE_MAX)] = HEALTH_PAGE,
    ids: bool = False,
) -> CurationHealthOut:
    """List the images that are unusable or odd, at thresholds the caller can move.

    Args:
        project_id: the project id.
        images: the image store.
        tasks: the task store (each image says its task).
        min_side: a short side below this many pixels is ``tiny``.
        max_aspect: a long side over short side above this is ``odd_shape``.
        min_contrast: a contrast below this is ``uniform``.
        dark: a brightness below this is ``dark``.
        bright: a brightness above this is ``bright``.
        min_sharpness: a sharpness below this is ``blurry``.
        task: count and list only the images of this task.
        tile: the tile whose rows to list, a page at a time.
        offset: the first row of the page.
        limit: the rows of the page.
        ids: also give the ids of every row of the tile.

    Returns:
        ``ready``, ``measured``, ``total``, the ``thresholds``, and in the scope ``counts`` by issue,
        ``tiles``, the page ``rows`` of ``tile`` and ``rows_total``; with ``ids`` and a ``tile``, ``ids``
        (every row of the tile); see ``ml/curation/health_report.py``. 404 ``project_not_found`` or
        ``task_not_found``.
    """
    if task is not None:
        tasks.get(project_id, task)
    limits = Thresholds(min_side, max_aspect, min_contrast, dark, bright, min_sharpness)
    found = build_health(
        images, tasks, project_id, limits, task, (tile, offset, limit), ids and tile is not None
    )
    return CurationHealthOut.model_validate(found)


@router.get("/projects/{project_id}/curation/health/flags")
def curation_health_flags(
    project_id: str,
    images: ImagesDep,
    ids: Annotated[str, Query(max_length=IDS_QUERY_MAX)],
    min_side: Annotated[int, Query(ge=1, le=100_000)] = Thresholds.min_side,
    max_aspect: Annotated[float, Query(ge=1, le=1000)] = Thresholds.max_aspect,
    min_contrast: Annotated[float, Query(ge=0, le=1)] = Thresholds.min_contrast,
    dark: Annotated[float, Query(ge=0, le=1)] = Thresholds.dark,
    bright: Annotated[float, Query(ge=0, le=1)] = Thresholds.bright,
    min_sharpness: Annotated[float, Query(ge=0, le=1_000_000)] = Thresholds.min_sharpness,
) -> HealthFlagsOut:
    """Give the health tiles that flag some images (the chips of the images a screen shows).

    Args:
        project_id: the project id.
        images: the image store.
        ids: the images, a comma list of at most ``images_schemas.IDS_MAX``.
        min_side: a short side below this many pixels is ``tiny``.
        max_aspect: a long side over short side above this is ``odd_shape``.
        min_contrast: a contrast below this is ``uniform``.
        dark: a brightness below this is ``dark``.
        bright: a brightness above this is ``bright``.
        min_sharpness: a sharpness below this is ``blurry``.

    Returns:
        ``flagged``: image id to its tiles (``unusable``, ``odd``, ``exposure``, ``blurry``); an image nothing
        flags is left out. 404 ``project_not_found``; 422 ``invalid_request`` with more than
        ``images_schemas.IDS_MAX`` ids.
    """
    limits = Thresholds(min_side, max_aspect, min_contrast, dark, bright, min_sharpness)
    return HealthFlagsOut.model_validate(
        {"flagged": health_flags(images, project_id, parse_ids(ids) or [], limits)}
    )


@router.get("/projects/{project_id}/curation/picks")
def curation_picks(
    project_id: str,
    images: ImagesDep,
    labels: LabelsDep,
    tasks: TasksDep,
    count: Annotated[int, Query(ge=1, le=500)] = 20,
    task: Annotated[int | None, Query(ge=1)] = None,
    annotation_type: Annotated[str | None, Query(alias="type")] = None,
) -> PicksOut:
    """Pick diverse images to label next, before any model exists.

    Args:
        project_id: the project id.
        images: the image store.
        labels: the label store.
        tasks: the task store.
        count: how many images to pick (1 to 500).
        task: only the images of this task (all when not given).
        annotation_type: the annotation type (the default type of the project when not given).

    Returns:
        ``ready``, ``reason``, ``taught`` and the ``picks`` (see ``ml/curation/picks_report.py``); 404
        ``project_not_found``, ``type_not_found`` or ``task_not_found``.
    """
    project = images.projects.get(project_id)
    kind = annotation_type or default_type(project)
    return PicksOut.model_validate(build_picks(images, labels, tasks, project_id, kind, count, task))


@router.get("/projects/{project_id}/curation/findings")
def curation_findings(
    project_id: str,
    images: ImagesDep,
    labels: LabelsDep,
    tasks: TasksDep,
    annotation_type: Annotated[str | None, Query(alias="type")] = None,
    task: Annotated[int | None, Query(ge=1)] = None,
    check: Literal["leaks", "duplicates", "similar"] | None = None,
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=FINDINGS_PAGE_MAX)] = FINDINGS_PAGE,
) -> FindingsOut:
    """Count the duplicates, similar images and leaks of a scope, with a page of the groups of one check.

    Args:
        project_id: the project id.
        images: the image store.
        labels: the label store.
        tasks: the task store.
        annotation_type: the annotation type whose roles are read (the default type of the project when not
            given).
        task: count and list only the groups with an image in this task.
        check: the check whose groups to list, a page at a time.
        offset: the first group of the page.
        limit: the groups of the page.

    Returns:
        ``ready``, the thresholds, ``covered`` of the ``scope_images`` (the images the groups
        cover: fewer while the embeddings are being made), and in the scope ``counts`` and
        ``images`` of each check, the page ``groups`` of ``check`` and ``groups_total`` (see
        ``ml/curation/report.py``); 404
        ``project_not_found``, ``type_not_found`` or ``task_not_found``.
    """
    project = images.projects.get(project_id)
    if task is not None:
        tasks.get(project_id, task)
    kind = annotation_type or default_type(project)
    return FindingsOut.model_validate(
        build_report(images, labels, tasks, project_id, kind, task, (check, offset, limit))
    )


@router.get("/projects/{project_id}/curation/findings/flags")
def curation_finding_flags(
    project_id: str,
    images: ImagesDep,
    labels: LabelsDep,
    tasks: TasksDep,
    ids: Annotated[str, Query(max_length=IDS_QUERY_MAX)],
    annotation_type: Annotated[str | None, Query(alias="type")] = None,
) -> FindingFlagsOut:
    """Give the leaks and duplicates some images are part of (the chips of the images a screen shows).

    Args:
        project_id: the project id.
        images: the image store.
        labels: the label store.
        tasks: the task store.
        ids: the images, a comma list of at most ``images_schemas.IDS_MAX``.
        annotation_type: the annotation type whose roles are read (the default type of the project when not
            given).

    Returns:
        ``flagged``: image id to ``leak`` and ``duplicate``; an image in no group is left out. 404
        ``project_not_found`` or ``type_not_found``; 422 ``invalid_request`` with more than
        ``images_schemas.IDS_MAX`` ids.
    """
    kind = annotation_type or default_type(images.projects.get(project_id))
    flagged = finding_flags(images, labels, tasks, project_id, kind, parse_ids(ids) or [])
    return FindingFlagsOut.model_validate({"flagged": flagged})
