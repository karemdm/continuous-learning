"""Routes of the tracks of the objects of a video: the tracks it has and filling the frames between keyframes.

``GET .../types/{annotation_type}/videos/{video}/tracks`` sums up the tracks of a video (class, keyframe frame
numbers, held objects) with the number a new track takes, for boxes and for polygons and masks;
``POST .../tracks/{track}/interpolate`` fills the frames between the keyframes of a track with interpolated
boxes (``labeling/boxes/tracks.py``); ``POST .../tracks/{track}/propagate`` queues the job that follows the
object of a track on one frame through the next (or previous) frames with SAM 2.1 (``ml/video/propagate.py``).
An object gets or leaves a track through ``PUT .../labels/{image_id}/boxes`` or ``.../shapes``.
"""

from typing import Annotated, Literal

from fastapi import APIRouter, Path
from pydantic import BaseModel, Field

from continuous_learning.labeling.boxes.boxes import TRACK_MAX
from continuous_learning.labeling.followed import FRAMES_DEFAULT, FRAMES_MAX
from continuous_learning.ml.envs.devices import AUTO
from continuous_learning.ml.video.propagate import FollowRequest, submit_propagate
from continuous_learning.web.api.deps import (
    ComponentsDep,
    DevicesDep,
    ImagesDep,
    LabelsDep,
    SamHelpersDep,
    SchedulerDep,
)
from continuous_learning.web.api.job_schemas import JobOut, job_out
from continuous_learning.web.api.models.auto_learn_state import AfterLabelWrite
from continuous_learning.web.api.schemas import TYPE_PATH, Strict

router = APIRouter(prefix="/api")

VIDEO_PATH = TYPE_PATH + "/videos/{video}/tracks"
VideoId = Annotated[str, Path(min_length=1, max_length=64)]
TrackNumber = Annotated[int, Path(ge=1, le=TRACK_MAX)]


class TrackOut(BaseModel):
    """One track of a video: its class, the frame numbers of its keyframes and its held objects."""

    track: int
    class_id: str
    keyframes: list[int]
    filled: int


class VideoTracksOut(BaseModel):
    """Answer of ``GET .../videos/{video}/tracks``."""

    tracks: list[TrackOut]
    next_track: int


class TrackFillOut(BaseModel):
    """Answer of ``POST .../tracks/{track}/interpolate``: boxes put, frames changed, skipped and failed."""

    filled: int
    frames: int
    skipped: int
    failed: int


class FollowIn(Strict):
    """Body of ``POST .../tracks/{track}/propagate``: the keyframe, the way, the frames and the consent."""

    image_id: str = Field(min_length=1, max_length=64)
    direction: Literal["forward", "backward"] = "forward"
    frames: int = Field(default=FRAMES_DEFAULT, ge=1, le=FRAMES_MAX)
    consent: bool = False
    device: str = Field(default=AUTO, max_length=32)


@router.get(VIDEO_PATH)
def video_tracks(project_id: str, annotation_type: str, video: VideoId, labels: LabelsDep) -> VideoTracksOut:
    """Sum up the tracks of the objects of a video (boxes, or polygons and masks).

    Args:
        project_id: the project id.
        annotation_type: the annotation type id (its label must be a set of objects).
        video: the id of the video.
        labels: the label store.

    Returns:
        The tracks by number and the next free number; 422 ``type_not_available`` for a type of classes.
    """
    found = labels.video_tracks(project_id, video, annotation_type=annotation_type)
    return VideoTracksOut(
        tracks=[
            TrackOut(
                track=item.track, class_id=item.class_id, keyframes=list(item.keyframes), filled=item.filled
            )
            for item in found.tracks
        ],
        next_track=found.next_track,
    )


@router.post(VIDEO_PATH + "/{track}/interpolate", dependencies=[AfterLabelWrite])
def interpolate_track(
    project_id: str, annotation_type: str, video: VideoId, track: TrackNumber, labels: LabelsDep
) -> TrackFillOut:
    """Fill the frames between the keyframes of a track with interpolated boxes.

    Args:
        project_id: the project id.
        annotation_type: the annotation type id (its label must be a set of boxes).
        video: the id of the video.
        track: the track.
        labels: the label store.

    Returns:
        The boxes put, the frames changed, the frames left without a box (kept to measure, class marked
        absent) and the frames that failed.
    """
    done = labels.interpolate_track(project_id, video, track, annotation_type=annotation_type)
    return TrackFillOut(filled=done.filled, frames=done.frames, skipped=done.skipped, failed=done.failed)


@router.post(VIDEO_PATH + "/{track}/propagate")
def propagate_track(
    project_id: str,
    annotation_type: str,
    video: VideoId,
    track: TrackNumber,
    body: FollowIn,
    scheduler: SchedulerDep,
    labels: LabelsDep,
    images: ImagesDep,
    components: ComponentsDep,
    devices: DevicesDep,
    helpers: SamHelpersDep,
) -> JobOut:
    """Queue the job that follows the object of a track on a frame through the next or previous frames.

    Args:
        project_id: the project id.
        annotation_type: the annotation type id (its label must be a set of objects).
        video: the id of the video.
        track: the track.
        body: the keyframe, the way (``forward`` or ``backward``), the most frames, the consent to download
            the weights and the device.
        scheduler: the job queue.
        labels: the label store.
        images: the image store.
        components: the component catalogue.
        devices: the device probe.
        helpers: the warm workers of click-to-segment (only their test knobs are read).

    Returns:
        The job; 422 ``invalid_request`` (``image_id``: not a frame of the video with a person's object of the
        track; ``direction``: no frame that way), 409 ``weights_consent_required`` or
        ``component_not_installed``, 503 ``ml_python_unavailable``.
    """
    request = FollowRequest(
        project_id,
        annotation_type,
        video,
        track,
        body.image_id,
        body.direction,
        body.frames,
        body.consent,
    )
    job = submit_propagate(
        scheduler, labels, images, components, devices, request, body.device, test=helpers.test
    )
    return job_out(job)
