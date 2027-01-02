"""The ``ml_video_propagate`` job: follow one object of a track through the frames of its video with SAM 2.1.

The person picks the keyframe (an object of a track that is not held) and a way, forward or backward; the
frames come from ``labeling/followed.py`` (at most ``FRAMES_MAX``, never past the next keyframe of the track).
One job, on the lane of its device:

1. **Weights.** The SAM 2.1 variant of the device, with the pinned weights of the component catalogue: they
   are downloaded only when the request gave ``consent`` (otherwise it is refused before queueing with
   ``weights_consent_required``, as click-to-segment), from the repository and revision the catalogue pins,
   and a SHA-256 mismatch deletes them (``ml/catalog/weights.py``). MobileSAM has no video predictor.
2. **Prompt.** The keyframe's mask (a polygon is painted into one) or its box, in pixels of the frame.
3. **Worker.** ``workers/sam.py`` (``propagate``, the SAM 2.1 video predictor of the ``sam`` extra) reads
   the frames one at a time and writes the mask of each frame where it still sees the object.
4. **Labels.** Each of those frames gets a held object of the keyframe's class and track (a mask, or the box
   around it), as ``labeling/followed.py`` says. Nothing is written when the job is cancelled or fails.

The plan is read again when the job starts, so a keyframe moved or deleted while it waited is followed as it
is then (or the job fails with ``invalid_request``). The job resumes like the other ML jobs: a clean stop puts
it back in the queue and a cancelled or interrupted one can be resumed (``core/restart.py``); it is made again
from the same keyframe, way and frame count (``resume_propagate``) and follows from the keyframe again, since
nothing is written before the end. The run folder is ``<workspace>/runs/<job id>/``; it is
removed when the job ends and kept after a failure for its ``worker.log``.
"""

import shutil
from collections.abc import Mapping
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

from continuous_learning.core.download import DownloadCancelled
from continuous_learning.core.errors_labels import InvalidRequest
from continuous_learning.core.errors_projects import DamagedFile
from continuous_learning.core.job import Job
from continuous_learning.core.job_entry import JobContext
from continuous_learning.core.phases import download_progress
from continuous_learning.core.restart import Resume
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.storage import JsonObject
from continuous_learning.core.threads import cpu_threads
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.boxes.boxes import BOX
from continuous_learning.labeling.followed import FORWARD, FRAMES_DEFAULT, FollowPlan
from continuous_learning.labeling.labels import Labels
from continuous_learning.labeling.shapes.geometry import Mask, polygon_to_mask
from continuous_learning.labeling.shapes.mask_files import resolve
from continuous_learning.labeling.shapes.mask_pixels import decode_png, encode_png
from continuous_learning.labeling.shapes.shapes import POLYGON, polygon_of
from continuous_learning.ml.catalog.components import Components, check_installed
from continuous_learning.ml.catalog.weights import ensure_weights, is_cached, require_consent
from continuous_learning.ml.core.protocol import PROTOCOL_VERSION
from continuous_learning.ml.core.run_folder import run_dir
from continuous_learning.ml.core.runner import Limits, run_worker
from continuous_learning.ml.envs.devices import AUTO, CPU, DeviceProbe, resolve_device
from continuous_learning.ml.segmentation.sam import DEFAULT_COMPONENT, SamChoice, choose

PROPAGATE = "ml_video_propagate"
RESUME_PROPAGATE = "video.propagate"  # how ``resume_propagate`` is named in the ``Resume`` of its job
OPERATION = "propagate"
PROMPT_FILE = "prompt.png"


@dataclass(frozen=True)
class FollowRequest:
    """What a person asked to follow.

    Attributes:
        project_id: the project.
        annotation_type: the annotation type (boxes, or polygons and masks).
        video: the id of the video.
        track: the track.
        image_id: the keyframe.
        direction: ``forward`` or ``backward``.
        count: the most frames after (or before) the keyframe.
        consent: whether the person agreed to download the weights.
    """

    project_id: str
    annotation_type: str
    video: str
    track: int
    image_id: str
    direction: str = FORWARD
    count: int = FRAMES_DEFAULT
    consent: bool = False

    def plan(self, labels: Labels) -> FollowPlan:
        """Read the keyframe's object and the frames of the follow now.

        Args:
            labels: the label store.

        Returns:
            The plan (``labeling/followed.py``).
        """
        return labels.follow_plan(
            self.project_id,
            self.video,
            self.track,
            self.image_id,
            annotation_type=self.annotation_type,
            direction=self.direction,
            count=self.count,
        )


def pixel_box(bbox: list[float], width: int, height: int) -> list[float]:
    """Turn a relative ``[x, y, width, height]`` box into the corners in pixels the predictor reads.

    Args:
        bbox: the relative box.
        width: the width of the frame in pixels.
        height: the height of the frame in pixels.

    Returns:
        ``[x0, y0, x1, y1]`` in pixels.
    """
    x, y, w, h = (float(value) for value in bbox)
    return [x * width, y * height, (x + w) * width, (y + h) * height]


def write_prompt(labels: Labels, project_id: str, plan: FollowPlan, folder: Path) -> JsonObject:
    """Give the prompt of the keyframe's object as the worker reads it.

    Args:
        labels: the label store.
        project_id: the project.
        plan: the follow.
        folder: the run folder (a polygon is painted into a mask file there).

    Returns:
        ``{box: [x0, y0, x1, y1]}`` in pixels for a box, ``{mask: path}`` for a polygon or a mask.

    Raises:
        DamagedFile: if the file of the keyframe's mask is missing.
    """
    keyframe = plan.frames[0]
    record = labels.images.load(project_id)[keyframe]
    item = plan.keyframe
    if item.get("kind") == BOX:
        return {"box": pixel_box(list(item["bbox"]), record.width, record.height)}
    if item.get("kind") == POLYGON:
        target = folder / PROMPT_FILE
        target.write_bytes(encode_png(polygon_to_mask(polygon_of(item), record.width, record.height)))
        return {"mask": str(target)}
    path = resolve(labels.projects.path_of(project_id), keyframe, str(item.get("png", "")))
    if path is None or not path.is_file():
        raise DamagedFile(path or folder)
    return {"mask": str(path)}


def build_spec(
    job_id: str,
    choice: SamChoice,
    device: str,
    weights: Path | None,
    frames: list[dict[str, str]],
    prompt: JsonObject,
    out_dir: Path,
    test: Mapping[str, Any] | None = None,
) -> JsonObject:
    """Write down everything the worker needs.

    Args:
        job_id: the job id.
        choice: the component and variant.
        device: the device id.
        weights: the cached weights file, or None.
        frames: ``[{id, path}]``, the keyframe first.
        prompt: the keyframe's box or mask (``write_prompt``).
        out_dir: where the worker writes the masks.
        test: knobs only the tests set (``fake``, ``lost_at``).

    Returns:
        The spec.
    """
    component, variant = choice.component, choice.variant
    spec: JsonObject = {
        "protocol": PROTOCOL_VERSION,
        "job": job_id,
        "op": OPERATION,
        "family": component.id,
        "family_version": component.version,
        "worker": str(component.worker),
        "variant": variant.id,
        "device": device,
        "threads": cpu_threads() if device == CPU else 0,
        "seed": 0,
        "params": {},
        "component": {
            "id": component.id,
            "model": variant.model,
            "size": component.preprocessing["size"],
            "weights": None if weights is None else str(weights),
        },
        "inputs": {"frames": frames, "prompt": prompt},
        "out_dir": str(out_dir),
    }
    if test:
        spec["test"] = dict(test)
    return spec


def read_masks(labels: Labels, project_id: str, found: list[JsonObject]) -> dict[str, Mask]:
    """Read the masks the worker wrote.

    Args:
        labels: the label store.
        project_id: the project.
        found: the ``frames`` of the result of the worker: ``[{id, png}]``.

    Returns:
        The mask of each frame, by image id.
    """
    records = labels.images.load(project_id)
    masks: dict[str, Mask] = {}
    for item in found:
        record = records.get(str(item["id"]))
        if record is not None:
            masks[record.id] = decode_png(Path(str(item["png"])).read_bytes(), record.width, record.height)
    return masks


def run_propagate(
    labels: Labels,
    images: Images,
    python: Path,
    request: FollowRequest,
    choice: SamChoice,
    device: str,
    limits: Limits | None,
    test: Mapping[str, Any] | None,
    context: JobContext,
) -> JsonObject:
    """Run the job (the function the scheduler calls).

    Args:
        labels: the label store.
        images: the image store (where the frames are).
        python: the ML Python.
        request: what to follow.
        choice: the component and variant.
        device: the device id (also the lane).
        limits: the watchdog times; None uses the defaults.
        test: knobs only the tests set.
        context: the job context.

    Returns:
        ``{frames, written, changed, skipped, failed, lost, cancelled}``: the frames of the follow after the
        keyframe, the held objects written, the frames changed, left as they were and failed, whether the
        object was lost before the last frame and whether the job was cancelled.
    """
    root = labels.projects.workspace.root
    result: JsonObject = {"frames": 0, "written": 0, "changed": 0, "skipped": 0, "failed": 0, "lost": False}
    try:
        weights = ensure_weights(
            root,
            choice.component,
            choice.variant,
            request.consent,
            download_progress(context),
            context.cancelled,
        )
    except DownloadCancelled:
        return {**result, "cancelled": True}
    plan = request.plan(labels)
    result["frames"] = len(plan.frames) - 1
    if len(plan.frames) < 2 or context.cancelled():
        return {**result, "cancelled": context.cancelled()}
    folder = run_dir(root, context.job_id)
    folder.mkdir(parents=True, exist_ok=True)
    records = labels.images.load(request.project_id)
    frames = [
        {"id": image_id, "path": str(images.original_path(image_id, records[image_id].extension))}
        for image_id in plan.frames
    ]
    prompt = write_prompt(labels, request.project_id, plan, folder)
    spec = build_spec(context.job_id, choice, device, weights, frames, prompt, folder / "out", test)
    outcome = run_worker(python, spec, folder, context, limits)
    worker = outcome.result
    result["lost"] = bool(worker.get("lost"))
    if outcome.cancelled or worker.get("cancelled"):
        shutil.rmtree(folder, ignore_errors=True)
        return {**result, "cancelled": True}
    masks = read_masks(labels, request.project_id, list(worker.get("frames") or []))
    report = labels.write_follow(request.project_id, plan, masks, annotation_type=request.annotation_type)
    shutil.rmtree(folder, ignore_errors=True)
    return {
        **result,
        "written": report.written,
        "changed": report.frames,
        "skipped": report.skipped,
        "failed": report.failed,
        "cancelled": False,
    }


def submit_propagate(
    scheduler: Scheduler,
    labels: Labels,
    images: Images,
    components: Components,
    devices: DeviceProbe,
    request: FollowRequest,
    device: str = AUTO,
    limits: Limits | None = None,
    test: Mapping[str, Any] | None = None,
) -> Job:
    """Queue a follow on the lane of its device, before the batch jobs queued there.

    Args:
        scheduler: the job queue.
        labels: the label store.
        images: the image store.
        components: the component catalogue.
        devices: the device probe of the ML Python.
        request: what to follow.
        device: ``auto`` or a device id.
        limits: the watchdog times; None uses the defaults.
        test: knobs only the tests set.

    Returns:
        The queued job; its ``device`` is the resolved device.

    Raises:
        ProjectNotFound: if the project does not exist.
        TypeNotFound: if the project does not have the annotation type.
        TypeNotAvailable: if the annotation type labels the class of the whole image.
        InvalidRequest: if the image is not a frame of the video with an object of a person of the track,
            there is no frame to follow into or the direction is neither way.
        DeviceUnavailable: if the device was not detected.
        MlPythonUnavailable: if the ML Python does not answer.
        ComponentNotInstalled: if the ML Python lacks a module of SAM 2.1 (the answer names the ``sam``
            extra).
        WeightsConsentRequired: if the weights must be downloaded and ``consent`` is false.
    """
    plan = request.plan(labels)
    if len(plan.frames) < 2:
        raise InvalidRequest("direction")
    component = components.get(DEFAULT_COMPONENT)
    probe = devices.get()
    resolved = resolve_device(device, probe)
    check_installed(component, probe)
    choice = choose(component, None, resolved)
    root = scheduler.workspace.root
    require_consent(root, component, choice.variant, request.consent)
    run = partial(run_propagate, labels, images, devices.python, request, choice, resolved, limits, test)
    params = {
        "type": request.annotation_type,
        "video": request.video,
        "track": request.track,
        "image_id": request.image_id,
        "direction": request.direction,
        "frames": len(plan.frames) - 1,
        "component": component.id,
        "variant": choice.variant.id,
        "device": resolved,
        "download": not is_cached(root, component, choice.variant),
    }
    resume = Resume(
        RESUME_PROPAGATE,
        {
            "project_id": request.project_id,
            "annotation_type": request.annotation_type,
            "video": request.video,
            "track": request.track,
            "image_id": request.image_id,
            "direction": request.direction,
            "count": request.count,
            "consent": request.consent,
            "device": resolved,
        },
    )
    return scheduler.submit(
        PROPAGATE, run, request.project_id, params, lane=resolved, resume=resume, first=True
    )


def resume_propagate(
    scheduler: Scheduler,
    labels: Labels,
    images: Images,
    components: Components,
    devices: DeviceProbe,
    *,
    project_id: str,
    annotation_type: str,
    video: str,
    track: int,
    image_id: str,
    direction: str,
    count: int,
    consent: bool,
    device: str,
) -> Job:
    """Make a follow again after a restart or a cancel.

    Args:
        scheduler: the job queue.
        labels: the label store.
        images: the image store.
        components: the component catalogue.
        devices: the device probe.
        project_id: the project.
        annotation_type: the annotation type.
        video: the id of the video.
        track: the track.
        image_id: the keyframe.
        direction: ``forward`` or ``backward``.
        count: the most frames after (or before) the keyframe.
        consent: whether downloading the weights was allowed.
        device: the device it ran on.

    Returns:
        The job, made again with its id (``Scheduler.remakes``).
    """
    request = FollowRequest(project_id, annotation_type, video, track, image_id, direction, count, consent)
    return submit_propagate(scheduler, labels, images, components, devices, request, device=device)
