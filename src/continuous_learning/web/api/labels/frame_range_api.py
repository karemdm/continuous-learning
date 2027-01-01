"""Route of the class for a range of frames: one class for every frame of a video from one frame to another.

``POST .../types/{annotation_type}/labels/frame-range`` takes a video, its first and last frame (image ids, in
either order) and a class, and labels every active frame of that video between them, both included, as a
bulk label of a person does (``via: batch``). The frames are in the order of their frame numbers
(``projects/image_records.frames_of``). Only frames without a label take the class: a frame that already
has one keeps it, and a frame kept to measure stays out (a range never takes an image out of the measure);
both are counted.
"""

from fastapi import APIRouter
from pydantic import Field

from continuous_learning.core.errors_labels import InvalidRequest
from continuous_learning.labeling.classes.constants import ROLE_MEASURE, ROLE_UNLABELED
from continuous_learning.labeling.classes.filters import ensure_image_class_type
from continuous_learning.projects.image_records import frames_of
from continuous_learning.web.api.deps import ImagesDep, LabelsDep
from continuous_learning.web.api.labels.labels_schemas import BulkOut
from continuous_learning.web.api.labels.labels_views import bulk_out
from continuous_learning.web.api.models.auto_learn_state import AfterLabelWrite
from continuous_learning.web.api.schemas import TYPE_PATH, Strict

router = APIRouter(prefix="/api")


class FrameRangeSet(Strict):
    """Body of ``POST .../labels/frame-range``: the video, the frames at both ends and the class."""

    video: str = Field(min_length=1, max_length=64)
    first: str = Field(min_length=1, max_length=64)
    last: str = Field(min_length=1, max_length=64)
    class_id: str


class FrameRangeOut(BulkOut):
    """Answer of the class for a range: the frames labelled, those that failed and those left as they were.

    ``measure`` counts the frames kept to measure and ``labeled`` those that already had a label.
    """

    measure: int
    labeled: int


def frames_between(frames: list[str], first: str, last: str) -> list[str]:
    """Give the frames from one frame to another, both included, in the order of the video.

    Args:
        frames: the frames of the video in order.
        first: one end.
        last: the other end (before or after ``first``).

    Returns:
        The frames between them.

    Raises:
        InvalidRequest: if an end is not a frame of the video.
    """
    for name, image_id in (("first", first), ("last", last)):
        if image_id not in frames:
            raise InvalidRequest(name)
    start, end = sorted((frames.index(first), frames.index(last)))
    return frames[start : end + 1]


@router.post(TYPE_PATH + "/labels/frame-range", dependencies=[AfterLabelWrite])
def label_frame_range(
    project_id: str, annotation_type: str, body: FrameRangeSet, labels: LabelsDep, images: ImagesDep
) -> FrameRangeOut:
    """Give one class to every frame of a video from one frame to another, as a person.

    Args:
        project_id: the project id.
        annotation_type: the annotation type id (its label must be the class of the whole image).
        body: the video, both ends and the class.
        labels: the label store.
        images: the image store.

    Returns:
        The frames labelled, the ones that failed with their error code, and the numbers left as they were
        (kept to measure, already labelled); 422 ``invalid_request`` when an end is not a frame of the video,
        422 ``type_not_available`` for a type of objects.
    """
    ensure_image_class_type(annotation_type)
    chosen = frames_between(frames_of(images.active(project_id), body.video), body.first, body.last)
    roles = labels.roles(project_id, annotation_type)
    free = [image_id for image_id in chosen if roles.get(image_id, ROLE_UNLABELED) == ROLE_UNLABELED]
    measure = sum(1 for image_id in chosen if roles.get(image_id) == ROLE_MEASURE)
    report = bulk_out(labels.bulk_set(project_id, free, body.class_id, annotation_type=annotation_type))
    return FrameRangeOut(
        updated=report.updated,
        failed=report.failed,
        measure=measure,
        labeled=len(chosen) - len(free) - measure,
    )
