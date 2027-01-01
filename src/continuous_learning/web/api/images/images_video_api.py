"""The videos of a project, and importing the frames of one: the plan (the frames a choice takes); the job."""

from collections import Counter

from fastapi import APIRouter
from pydantic import BaseModel, Field

from continuous_learning.core.errors_labels import InvalidRequest
from continuous_learning.core.system_folders import ensure_outside_workspace
from continuous_learning.data.importing.video_ingest import (
    DEFAULT_EVERY_SECONDS,
    DEFAULT_MAX_FRAMES,
    MAX_FRAMES_LIMIT,
    MIN_EVERY_SECONDS,
    FramePlan,
    check_video,
    frame_numbers,
    frame_range,
    plan_summary,
    project_videos,
)
from continuous_learning.ml.video.video_job import (
    plan_thumbs,
    preview_video,
    probe_video,
    submit_import_video,
)
from continuous_learning.web.api.deps import (
    ACCEPTED,
    DevicesDep,
    ImagesDep,
    ProjectsDep,
    SchedulerDep,
    TasksDep,
)
from continuous_learning.web.api.images.images_schemas import VideoPlanOut
from continuous_learning.web.api.job_schemas import JobOut, job_out
from continuous_learning.web.api.schemas import Strict
from continuous_learning.web.api.typed_path import TypedPath

router = APIRouter(prefix="/api")

EVERY_FRAMES_MAX = 100_000
EVERY_SECONDS_MAX = 3600.0
THUMBS_MAX = 12


class VideoFramesIn(Strict):
    """The video and how its frames are taken.

    ``every_frames`` (one frame every N frames) and ``every_seconds`` (one every X seconds, 1 by default)
    exclude each other; ``start`` and ``end`` are seconds of the video (finite; an end past the video is its
    end); ``max_frames`` caps the frames taken,
    spread over the range; ``skip_similar`` (on by default) leaves out a frame nearly equal to the last frame
    taken.
    """

    path: TypedPath
    every_frames: int | None = Field(default=None, ge=1, le=EVERY_FRAMES_MAX)
    every_seconds: float | None = Field(default=None, ge=MIN_EVERY_SECONDS, le=EVERY_SECONDS_MAX)
    start: float = Field(default=0.0, ge=0, allow_inf_nan=False)
    end: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    max_frames: int = Field(default=DEFAULT_MAX_FRAMES, ge=1, le=MAX_FRAMES_LIMIT)
    skip_similar: bool = True


class VideoPlanIn(VideoFramesIn):
    """Body of ``POST .../images/import-video/plan``: the video, the plan and the thumbnails asked for.

    ``thumbs``: how many small pictures of the part of the video the frames are taken from come back (none by
    default), spread over it.
    """

    thumbs: int = Field(default=0, ge=0, le=THUMBS_MAX)


class VideoImportIn(VideoFramesIn):
    """Body of ``POST .../images/import-video``: the plan, and the task the frames go to."""

    task_name: str | None = None
    job_size: int | None = None


class ProjectVideoOut(BaseModel):
    """A video of the project: its id, the name it was imported with, its active frames and frame rate."""

    id: str
    name: str
    frames: int
    fps: float


class ProjectVideosOut(BaseModel):
    """Answer of ``GET /api/projects/{id}/videos``."""

    videos: list[ProjectVideoOut]


@router.get("/projects/{project_id}/videos")
def list_videos(project_id: str, images: ImagesDep) -> ProjectVideosOut:
    """List the videos the active images of a project come from.

    Args:
        project_id: the project id.
        images: the image store.

    Returns:
        Each video with at least one active frame, sorted by name then id; a video whose facts cannot be read
        is named by its id (frame rate 0).

    Raises:
        ProjectNotFound: (404) if there is no such project.
    """
    counts = Counter(
        record.video.video for record in images.active(project_id).values() if record.video is not None
    )
    kept = project_videos(images.projects.path_of(project_id))
    found = [
        ProjectVideoOut(
            id=video,
            name=str(kept.get(video, {}).get("name") or video),
            frames=frames,
            fps=float(kept.get(video, {}).get("fps") or 0.0),
        )
        for video, frames in counts.items()
    ]
    return ProjectVideosOut(videos=sorted(found, key=lambda item: (item.name.casefold(), item.id)))


def plan_of(body: VideoFramesIn) -> FramePlan:
    """Read the plan of a request.

    Args:
        body: the request.

    Returns:
        The plan.

    Raises:
        InvalidRequest: if both ``every_frames`` and ``every_seconds`` were given.
    """
    if body.every_frames is not None and body.every_seconds is not None:
        raise InvalidRequest("every_frames, every_seconds")
    seconds = DEFAULT_EVERY_SECONDS if body.every_seconds is None else body.every_seconds
    return FramePlan(body.every_frames, seconds, body.start, body.end, body.max_frames, body.skip_similar)


@router.post("/projects/{project_id}/images/import-video/plan")
def plan_video_import(
    project_id: str, body: VideoPlanIn, projects: ProjectsDep, images: ImagesDep, devices: DevicesDep
) -> VideoPlanOut:
    """Read a video and say which frames an import with these choices takes; nothing is imported.

    The video is read once (its facts and thumbnails spread over it are kept), so another choice for the same
    video is answered from what was read.

    Args:
        project_id: the project id.
        body: the video and the plan.
        projects: the project store.
        images: the image store.
        devices: the device probe (it gives the ML Python, where OpenCV reads the video).

    Returns:
        The ``VideoPlanOut``: the video, the plan (the choices, ``count``, ``first``, ``last`` and ``capped``;
        ``count`` is before the nearly equal frames are skipped, which only reading every frame tells) and
        the thumbnails, between the first and the last frame taken (empty unless asked for).

    Raises:
        FileNotFound: (422) if the file does not exist.
        VideoTypeUnsupported: (422) if it is not a video by its extension.
        PathInsideWorkspace: (422) if it is inside the data folder of the app.
        VideoExtraMissing: (409) if the ``video`` extra is not installed.
        VideoNotReadable: (422) if the video cannot be read.
        VideoRangeEmpty: (422) if no frame lies between the start and the end.
        InvalidRequest: (422) if both ``every_frames`` and ``every_seconds`` were given.
    """
    projects.get(project_id)
    plan = plan_of(body)
    video = check_video(body.path)
    ensure_outside_workspace(video, images.projects.workspace.root, body.path)
    info = preview_video(images, devices, video) if body.thumbs else probe_video(images, devices, video)
    frames = frame_numbers(info, plan) if body.thumbs else []
    thumbs = plan_thumbs(images, devices, video, info, frames, body.thumbs) if frames else []
    return VideoPlanOut.model_validate({**plan_summary(info, plan, video.name), "thumbs": thumbs})


@router.post("/projects/{project_id}/images/import-video", status_code=ACCEPTED)
def import_video(
    project_id: str,
    body: VideoImportIn,
    projects: ProjectsDep,
    images: ImagesDep,
    scheduler: SchedulerDep,
    tasks: TasksDep,
    devices: DevicesDep,
) -> JobOut:
    """Queue the import of the frames of a video as images of one new task (closed).

    The video is probed first, so a start past its end is refused here and not by the job. The frames are
    ordinary images: each keeps the ``video``, ``frame`` and ``time`` it comes from and the group
    ``video:<id>``; the video is copied into the project (``videos/``).

    Args:
        project_id: the project id.
        body: the video, the plan, ``task_name`` (default ``Task <n>``) and ``job_size`` (images per job).
        projects: the project store.
        images: the image store.
        scheduler: the job queue.
        tasks: the task store.
        devices: the device probe.

    Returns:
        The queued ``import_images`` job (202); its result is that of a folder import with ``video`` (``id``,
        ``name``, what was read of it, ``taken`` and ``skipped``).

    Raises:
        ImportInProgress: (409) if the project already has an import queued or running.
        VideoExtraMissing: (409) if the ``video`` extra is not installed.
        FileNotFound: (422) if the file does not exist.
        VideoTypeUnsupported: (422) if it is not a video by its extension.
        PathInsideWorkspace: (422) if it is inside the data folder of the app.
        TaskNameTaken: (409) if another task has the name.
        JobSizeInvalid: (422) if ``job_size`` is not a whole number from 1 to 100000.
        VideoNotReadable: (422) if the video cannot be read.
        VideoRangeEmpty: (422) if no frame lies between the start and the end.
        InvalidRequest: (422) if both ``every_frames`` and ``every_seconds`` were given.
    """
    projects.get(project_id)
    plan = plan_of(body)
    video = check_video(body.path)
    ensure_outside_workspace(video, images.projects.workspace.root, body.path)
    target = tasks.target(project_id, body.task_name, body.job_size)
    frame_range(probe_video(images, devices, video), plan)  # refused now rather than by the job
    return job_out(submit_import_video(scheduler, images, devices, project_id, video, plan, target))
