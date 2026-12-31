"""The import of a video: its frames become images of a task, by the same ``import_images`` job as a folder.

The video is read in the ML Python by ``ml/workers/video_frames.py`` (OpenCV, the ``video`` extra): ``probe``
answers at once for the plan the interface shows (``video_thumbs`` adds a few small frames); the job probes
again, copies the video into the project (``videos/``), has the worker write the frames of the plan to its run
folder and imports them as the files of a folder import (``import_going_on``): the same progress, cancel,
duplicates and task, and an import that the app stopped goes on where it was (frames already written are not
read again, images already added are not added again). Each image keeps the ``video``, ``frame`` and ``time``
it comes from and the group ``video:<id>``.
"""

import base64
import shutil
import tempfile
from functools import partial
from pathlib import Path

from continuous_learning.core.errors import AppError, Params
from continuous_learning.core.errors_data import VideoExtraMissing, VideoMissing, VideoNotReadable
from continuous_learning.core.job import Job
from continuous_learning.core.job_entry import JobContext, run_dir
from continuous_learning.core.phases import VIDEO, announce
from continuous_learning.core.restart import Resume
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.storage import JsonObject
from continuous_learning.data.importing.jobs import (
    import_going_on,
    report_result,
    submit_import,
    target_args,
    target_of,
    target_params,
)
from continuous_learning.data.importing.video_ingest import (
    FRAME_NAME,
    TIME_DIGITS,
    FramePlan,
    VideoInfo,
    check_info,
    frame_candidates,
    frame_file,
    frame_numbers,
    keep_original,
)
from continuous_learning.data.media.image_collect import hash_file
from continuous_learning.data.media.images import Images
from continuous_learning.ml.catalog.extras import missing_extra
from continuous_learning.ml.core.protocol import PROTOCOL_VERSION
from continuous_learning.ml.core.runner import run_worker
from continuous_learning.ml.envs.devices import DeviceProbe
from continuous_learning.paths import WORKERS_DIR
from continuous_learning.projects.image_records import UPLOAD_FOLDER, Collected, ImportReport
from continuous_learning.projects.tasks import ImportTarget, Tasks

WORKER = WORKERS_DIR / "video_frames.py"
FAMILY = "video-frames"
EXTRA = "video"  # the extra that reads videos in the ML Python
RESUME_VIDEO = "images.import_video"  # how ``resume_import_video`` is named in the ``Resume`` of its job
FRAMES_FOLDER = "frames"  # in the run folder of the job: the JPEG files the worker writes
PROBE_PREFIX = "video-probe-"  # a folder under the ``tmp`` of the workspace while a plan is probed
MISSING_MODULE = "ModuleNotFoundError"
THUMB_SIDE = 160  # pixels of the longer side of a thumbnail of the plan
THUMB_QUALITY = 80


class QuietContext:
    """The context of a probe that answers a request: no job to report to and nothing to cancel."""

    def progress(
        self, done: int, total: int, unit: str = "items", phase: str | None = None, kept: int = 0
    ) -> None:
        """Ignore the progress of the probe.

        Args:
            done: units done.
            total: units in all.
            unit: what the units count.
            phase: the step the worker is in.
            kept: units an earlier attempt finished.
        """

    def cancelled(self) -> bool:
        """Tell that a probe is never cancelled.

        Returns:
            False.
        """
        return False


def ensure_video_extra(devices: DeviceProbe) -> None:
    """Refuse to read a video when the ML Python does not answer or lacks the ``video`` extra.

    Args:
        devices: the device probe.

    Raises:
        MlPythonUnavailable: if the ML Python does not answer.
        VideoExtraMissing: if a module of the extra is missing there.
    """
    if missing_extra(devices, EXTRA):
        raise VideoExtraMissing()


def video_spec(
    job_id: str,
    op: str,
    video: Path,
    folder: Path | None = None,
    frames: list[int] | None = None,
    options: JsonObject | None = None,
) -> JsonObject:
    """Write down what the video worker needs.

    Args:
        job_id: the job id (empty for a probe that answers a request).
        op: ``probe`` or ``extract``.
        video: the video.
        folder: where ``extract`` writes the frames.
        frames: the frames ``extract`` writes.
        options: more parameters of ``extract`` (``max_side``, ``quality``).

    Returns:
        The spec; its ``name`` is the pattern of the frame files, so the worker writes the names the
        server reads.
    """
    return {
        "protocol": PROTOCOL_VERSION,
        "job": job_id,
        "op": op,
        "family": FAMILY,
        "family_version": 1,
        "worker": str(WORKER),
        "device": "cpu",
        "threads": 0,
        "seed": 0,
        "params": {"frames": frames or [], "name": FRAME_NAME, **(options or {})},
        "inputs": {"video": str(video), "folder": str(folder or "")},
    }


def worker_failure(error: AppError) -> AppError:
    """Tell a worker that could not load OpenCV from any other failure.

    Args:
        error: the error the worker ended with.

    Returns:
        ``VideoExtraMissing`` when the worker could not import a module, else the error itself.
    """
    if error.code == "worker_error" and error.params.get("error") == MISSING_MODULE:
        return VideoExtraMissing()
    return error


def probe_in(
    python: Path, video: Path, folder: Path, context: JobContext | QuietContext, job_id: str = ""
) -> VideoInfo:
    """Read the frame rate, the frames and the size of a video in the ML Python.

    Args:
        python: the ML Python.
        video: the video.
        folder: the run folder of the worker.
        context: where progress goes and the cancel comes from.
        job_id: the job id, empty for a request.

    Returns:
        What the worker read.

    Raises:
        VideoExtraMissing: if the ML Python has no OpenCV.
        VideoNotReadable: if the video has no frame rate, no frame or no size.
        AppError: any other failure of the worker.
    """
    try:
        outcome = run_worker(python, video_spec(job_id, "probe", video), folder, context, phase=VIDEO)
    except AppError as error:
        raise worker_failure(error) from error
    found = outcome.result
    info = VideoInfo(
        float(found.get("fps") or 0.0),
        int(found.get("frames") or 0),
        int(found.get("width") or 0),
        int(found.get("height") or 0),
    )
    check_info(info, video.name)
    return info


def request_folder(images: Images) -> Path:
    """Make the folder a worker that answers a request runs in, under the ``tmp`` of the workspace.

    Args:
        images: the image store (it gives the workspace).

    Returns:
        A new, empty folder; the caller removes it.
    """
    parent = images.projects.workspace.root / UPLOAD_FOLDER
    parent.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=PROBE_PREFIX, dir=parent))


def probe_video(images: Images, devices: DeviceProbe, video: Path) -> VideoInfo:
    """Probe a video for a request, in a folder of its own under the ``tmp`` of the workspace.

    Args:
        images: the image store (it gives the workspace).
        devices: the device probe (it gives the ML Python).
        video: the video, as checked by ``check_video``.

    Returns:
        What the worker read.

    Raises:
        VideoExtraMissing: if the ML Python has no OpenCV.
        VideoNotReadable: if the video cannot be read.
    """
    ensure_video_extra(devices)
    folder = request_folder(images)
    try:
        return probe_in(devices.python, video, folder, QuietContext())
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def video_thumbs(
    images: Images, devices: DeviceProbe, video: Path, fps: float, frames: list[int]
) -> list[JsonObject]:
    """Read a few frames of a video as small JPEG pictures, for the plan the interface shows.

    Args:
        images: the image store (it gives the workspace).
        devices: the device probe (it gives the ML Python).
        video: the video, as checked by ``check_video``.
        fps: its frame rate, for the time of each frame.
        frames: the frames to show, in order.

    Returns:
        One ``{frame, time, image}`` per frame the worker could read; ``image`` is a ``data:`` URL of a JPEG
        whose longer side has at most ``THUMB_SIDE`` pixels.

    Raises:
        VideoExtraMissing: if the ML Python has no OpenCV.
        AppError: any other failure of the worker.
    """
    folder = request_folder(images)
    try:
        written = folder / FRAMES_FOLDER
        options: JsonObject = {"max_side": THUMB_SIDE, "quality": THUMB_QUALITY}
        spec = video_spec("", "extract", video, written, frames, options)
        try:
            outcome = run_worker(devices.python, spec, folder, QuietContext())
        except AppError as error:
            raise worker_failure(error) from error
        thumbs: list[JsonObject] = []
        for number in outcome.result.get("written") or []:
            frame = int(number)
            data = base64.b64encode((written / frame_file(frame)).read_bytes()).decode("ascii")
            time = round(frame / fps, TIME_DIGITS)
            thumbs.append({"frame": frame, "time": time, "image": f"data:image/jpeg;base64,{data}"})
        return thumbs
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def run_import_video(
    images: Images,
    devices: DeviceProbe,
    project_id: str,
    video: Path,
    plan: FramePlan,
    context: JobContext,
    target: ImportTarget | None = None,
) -> JsonObject:
    """Take the frames of a video and import them (``import_going_on``).

    Args:
        images: the image store.
        devices: the device probe.
        project_id: the project to import into.
        video: the video.
        plan: which frames to take.
        context: the context of the job.
        target: the task that gets the new images.

    Returns:
        The result of an image import (``report_result``) with ``video``: ``id``, ``name``, what the probe
        read and ``taken`` (the frames written).

    Raises:
        VideoMissing: if the video is no longer at its path (the job may resume once it is back).
        VideoExtraMissing: if the ML Python has no OpenCV.
        VideoNotReadable: if the video cannot be read.
        VideoRangeEmpty: if the plan takes no frame.
    """
    if not video.is_file():  # moved since the import started: the frames read so far stay for Resume
        raise VideoMissing(str(video), video.name)
    folder = run_dir(images.projects.workspace.root, context.job_id)
    folder.mkdir(parents=True, exist_ok=True)
    info = probe_in(devices.python, video, folder, context, context.job_id)
    frames = frame_numbers(info, plan)
    if context.cancelled():
        return report_result(ImportReport(cancelled=True))
    announce(context, VIDEO)
    video_id = hash_file(video)
    if context.cancelled():
        return report_result(ImportReport(cancelled=True))
    frames_folder = folder / FRAMES_FOLDER
    spec = video_spec(context.job_id, "extract", video, frames_folder, frames)
    try:
        outcome = run_worker(devices.python, spec, folder, context, phase=VIDEO)
    except AppError as error:
        raise worker_failure(error) from error
    if outcome.cancelled:
        return report_result(ImportReport(cancelled=True))
    written = [int(frame) for frame in outcome.result.get("written") or []]
    if not written:
        raise VideoNotReadable(video.name)
    keep_original(images.projects.path_of(project_id), video, video_id, info, len(written))
    candidates = frame_candidates(frames_folder, video, video_id, info.fps, written)
    result = import_going_on(images, project_id, Collected(candidates, 0), context, False, target)
    result["video"] = {"id": video_id, "name": video.name, **info.to_json(), "taken": len(written)}
    return result


def submit_import_video(
    scheduler: Scheduler,
    images: Images,
    devices: DeviceProbe,
    project_id: str,
    video: Path,
    plan: FramePlan,
    target: ImportTarget | None = None,
) -> Job:
    """Queue the import of the frames of a video.

    Args:
        scheduler: the job queue.
        images: the image store.
        devices: the device probe.
        project_id: the project to import into.
        video: the video, as returned by ``check_video``.
        plan: which frames to take.
        target: the task that gets the new images, as checked by ``Tasks.target``.

    Returns:
        The queued ``import_images`` job.

    Raises:
        ProjectNotFound: if there is no such project.
        ImportInProgress: if the project already has an import queued or running.
        VideoExtraMissing: if the ML Python has no OpenCV.
    """
    ensure_video_extra(devices)
    run = partial(run_import_video, images, devices, project_id, video, plan, target=target)
    params: Params = {"source": "video", "path": str(video), "name": video.name}
    params.update(target_params(target))
    asked: JsonObject = {"project_id": project_id, "video": str(video), "plan": plan.to_json()}
    asked.update(target_args(target))
    return submit_import(scheduler, images, project_id, run, params, resume=Resume(RESUME_VIDEO, asked))


def resume_import_video(
    scheduler: Scheduler,
    images: Images,
    devices: DeviceProbe,
    tasks: Tasks,
    project_id: str,
    video: str,
    plan: JsonObject,
    target: JsonObject | None = None,
) -> Job:
    """Queue the import of a video again from the arguments of its ``Resume`` (``submit_import_video``).

    Args:
        scheduler: the job queue.
        images: the image store.
        devices: the device probe.
        tasks: the task store.
        project_id: the project to import into.
        video: the video.
        plan: the plan (``FramePlan.to_json``).
        target: the task that gets the new images (``target_args``), or None.

    Returns:
        The job.
    """
    place = target_of(tasks, target)
    return submit_import_video(
        scheduler, images, devices, project_id, Path(video), FramePlan.from_json(plan), place
    )
