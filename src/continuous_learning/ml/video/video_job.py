"""The import of a video: its frames become images of a task, by the same ``import_images`` job as a folder.

The video is read in the ML Python by ``ml/workers/video_frames.py`` (OpenCV, the ``video`` extra): ``probe``
answers at once for the plan the interface shows, and ``preview`` adds, in the same run, thumbnails spread
over the whole video that each plan picks from (``plan_thumbs``). The probe and the thumbnails are kept in
memory (``video_cache``), so a change of a choice reads nothing again and the job reuses the probe of the
plan. The job copies the video into the project (``videos/``), has the worker write the frames of the plan to
its run folder (leaving out, unless asked otherwise, the frames nearly equal to the last one written) and
imports them as the files of a folder import (``import_going_on``): the same progress,
cancel, duplicates and task, and an import that the app stopped goes on where it was (frames already written
are not read again, images already added are not added again). Each image keeps the ``video``, ``frame`` and
``time`` it comes from and the group ``video:<id>``.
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
    spread,
)
from continuous_learning.data.media.image_collect import hash_file
from continuous_learning.data.media.images import Images
from continuous_learning.ml.catalog.extras import missing_extra
from continuous_learning.ml.core.protocol import PROTOCOL_VERSION
from continuous_learning.ml.core.runner import run_worker
from continuous_learning.ml.envs.devices import DeviceProbe
from continuous_learning.ml.video.video_cache import CACHE, video_key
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
THUMB_POOL = 24  # thumbnails read once per video, spread over all of it; a plan shows some of them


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
        op: ``probe``, ``extract`` or ``preview``.
        video: the video.
        folder: where ``extract`` writes the frames.
        frames: the frames ``extract`` writes.
        options: more parameters of ``extract`` and ``preview`` (``max_side``, ``quality``, ``count``,
            ``skip_similar``).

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


def info_of(found: JsonObject, name: str) -> VideoInfo:
    """Read what the worker answered of a video, refusing one that cannot be read.

    Args:
        found: the result of ``probe`` or ``preview``.
        name: the name of the video, for the error.

    Returns:
        The facts of the video.

    Raises:
        VideoNotReadable: if the video has no frame rate, no frame or no size.
    """
    info = VideoInfo(
        float(found.get("fps") or 0.0),
        int(found.get("frames") or 0),
        int(found.get("width") or 0),
        int(found.get("height") or 0),
    )
    check_info(info, name)
    return info


def thumbs_of(found: JsonObject, written: Path, fps: float) -> list[JsonObject]:
    """Turn the frames the worker wrote into thumbnails.

    Args:
        found: the result of ``extract`` or ``preview`` (its ``written``).
        written: the folder of the frame files.
        fps: the frame rate, for the time of each frame.

    Returns:
        One ``{frame, time, image}`` per frame written; ``image`` is a ``data:`` URL of a JPEG.
    """
    thumbs: list[JsonObject] = []
    for number in found.get("written") or []:
        frame = int(number)
        data = base64.b64encode((written / frame_file(frame)).read_bytes()).decode("ascii")
        time = round(frame / fps, TIME_DIGITS)
        thumbs.append({"frame": frame, "time": time, "image": f"data:image/jpeg;base64,{data}"})
    return thumbs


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
    return info_of(outcome.result, video.name)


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
    """Probe a video for a request, in a folder of its own under the ``tmp`` of the workspace, once.

    A video probed before, unchanged since, is not read again (``video_cache``).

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
    key = video_key(video)
    known = CACHE.info(key)
    if known is not None:
        return known
    folder = request_folder(images)
    try:
        info = probe_in(devices.python, video, folder, QuietContext())
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    CACHE.keep_info(key, info)
    return info


def preview_video(images: Images, devices: DeviceProbe, video: Path) -> VideoInfo:
    """Probe a video and read thumbnails spread over all of it, in one run of the worker, once per video.

    Args:
        images: the image store (it gives the workspace).
        devices: the device probe (it gives the ML Python).
        video: the video, as checked by ``check_video``.

    Returns:
        What the worker read; the thumbnails are kept in ``video_cache`` for ``plan_thumbs``.

    Raises:
        VideoExtraMissing: if the ML Python has no OpenCV.
        VideoNotReadable: if the video cannot be read.
        AppError: any other failure of the worker.
    """
    ensure_video_extra(devices)
    key = video_key(video)
    known = CACHE.info(key)
    if known is not None and CACHE.pooled(key):
        return known
    folder = request_folder(images)
    try:
        written = folder / FRAMES_FOLDER
        options: JsonObject = {"max_side": THUMB_SIDE, "quality": THUMB_QUALITY, "count": THUMB_POOL}
        spec = video_spec("", "preview", video, written, None, options)
        try:
            outcome = run_worker(devices.python, spec, folder, QuietContext(), phase=VIDEO)
        except AppError as error:
            raise worker_failure(error) from error
        info = info_of(outcome.result, video.name)
        CACHE.keep_pool(key, info, thumbs_of(outcome.result, written, info.fps))
        return info
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def plan_thumbs(
    images: Images, devices: DeviceProbe, video: Path, info: VideoInfo, frames: list[int], most: int
) -> list[JsonObject]:
    """Give at most ``most`` thumbnails from the part of a video a plan takes its frames from.

    The thumbnails already read of the video (``preview_video``) are used when enough of them lie between the
    first and the last frame taken; otherwise frames taken are read (``video_thumbs``).

    Args:
        images: the image store (it gives the workspace).
        devices: the device probe (it gives the ML Python).
        video: the video, as checked by ``check_video``.
        info: what was read of it.
        frames: the frames the plan takes, in order (not empty).
        most: how many thumbnails at most.

    Returns:
        ``{frame, time, image}`` each, in order.
    """
    known = CACHE.thumbs(video_key(video))
    inside = sorted(frame for frame in known if frames[0] <= frame <= frames[-1])
    if len(inside) >= min(most, len(frames)):
        return [known[frame] for frame in spread(inside, most)]
    return video_thumbs(images, devices, video, info.fps, spread(frames, most))


def video_thumbs(
    images: Images, devices: DeviceProbe, video: Path, fps: float, frames: list[int]
) -> list[JsonObject]:
    """Read a few frames of a video as small JPEG pictures, for the plan the interface shows.

    A frame read before for the same video is not read again (``video_cache``); the worker reads only the
    others, and none at all when every frame is known.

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
    key = video_key(video)
    known = CACHE.thumbs(key, frames)
    missing = [frame for frame in frames if frame not in known]
    if missing:
        for thumb in read_thumbs(images, devices, video, fps, missing):
            known[int(thumb["frame"])] = thumb
        CACHE.keep_thumbs(key, [known[frame] for frame in missing if frame in known])
    return [known[frame] for frame in frames if frame in known]


def read_thumbs(
    images: Images, devices: DeviceProbe, video: Path, fps: float, frames: list[int]
) -> list[JsonObject]:
    """Have the worker read frames of a video as thumbnails, in a folder it removes.

    Args:
        images: the image store (it gives the workspace).
        devices: the device probe (it gives the ML Python).
        video: the video.
        fps: its frame rate, for the time of each frame.
        frames: the frames to read, in order.

    Returns:
        One ``{frame, time, image}`` per frame the worker could read.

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
        return thumbs_of(outcome.result, written, fps)
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def job_probe(python: Path, video: Path, folder: Path, context: JobContext) -> VideoInfo:
    """Give the probe of a video to its import job: the one the plan read, else a new one.

    Args:
        python: the ML Python.
        video: the video.
        folder: the run folder of the job.
        context: the context of the job.

    Returns:
        What was read of the video.
    """
    key = video_key(video)
    known = CACHE.info(key)
    if known is not None:
        return known
    info = probe_in(python, video, folder, context, context.job_id)
    CACHE.keep_info(key, info)
    return info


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
        read, ``taken`` (the frames written) and ``skipped`` (the frames of the plan left out as nearly equal
        to the frame written before them).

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
    info = job_probe(devices.python, video, folder, context)
    frames = frame_numbers(info, plan)
    if context.cancelled():
        return report_result(ImportReport(cancelled=True))
    announce(context, VIDEO)
    video_id = hash_file(video)
    if context.cancelled():
        return report_result(ImportReport(cancelled=True))
    frames_folder = folder / FRAMES_FOLDER
    options: JsonObject = {"skip_similar": plan.skip_similar}
    spec = video_spec(context.job_id, "extract", video, frames_folder, frames, options)
    try:
        outcome = run_worker(devices.python, spec, folder, context, phase=VIDEO)
    except AppError as error:
        raise worker_failure(error) from error
    if outcome.cancelled:
        return report_result(ImportReport(cancelled=True))
    written = [int(frame) for frame in outcome.result.get("written") or []]
    if not written:
        raise VideoNotReadable(video.name)
    skipped = len(outcome.result.get("skipped") or [])
    keep_original(images.projects.path_of(project_id), video, video_id, info, len(written), skipped)
    candidates = frame_candidates(frames_folder, video, video_id, info.fps, written)
    result = import_going_on(images, project_id, Collected(candidates, 0), context, False, target)
    result["video"] = {
        "id": video_id,
        "name": video.name,
        **info.to_json(),
        "taken": len(written),
        "skipped": skipped,
    }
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
