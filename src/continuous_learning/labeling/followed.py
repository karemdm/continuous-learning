"""Following one object of a track through the frames of its video: what may be followed and what it writes.

A person picks an object of a track on a frame of a video (its keyframe: a box, a polygon or a mask that is
not held) and a model follows it forward or backward through the next frames (``ml/video/propagate.py``). The
frames of the follow are those of the video in order (``tracks.video_frames``) after or before the keyframe,
at most the number asked for, and never past the next keyframe of the same track: a person's object is where
the follow ends.

Each frame where the model still sees the object gets one object of the keyframe's class and track, held
(``interpolated: true``): a mask in a type of polygons and masks, the box around the mask in a type of boxes.
As with interpolation (``tracks.with_fill``), the held objects the track had on the frame go first, a frame
kept to measure (its reference not seen by a person) and a frame where the track has a person's object are
never written, and a frame where the class is marked absent gets no object.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial

from continuous_learning.core.errors_labels import InvalidRequest
from continuous_learning.core.storage import JsonObject, utc_now
from continuous_learning.labeling.boxes.boxes import (
    BOX,
    box_json,
    is_interpolated,
    track_of,
    with_track,
)
from continuous_learning.labeling.boxes.tracks import TrackLabels, keyframes, video_frames
from continuous_learning.labeling.classes.constants import HUMAN
from continuous_learning.labeling.classes.filters import ensure_object_type
from continuous_learning.labeling.classes.records import LabelRecord, stamp_of
from continuous_learning.labeling.shapes.geometry import Mask
from continuous_learning.labeling.shapes.mask_files import relative_path, write_mask
from continuous_learning.labeling.shapes.mask_pixels import encode_png, mask_extent, mask_name
from continuous_learning.labeling.shapes.shapes import MASK
from continuous_learning.projects.classes import find
from continuous_learning.projects.image_records import ImageRecord
from continuous_learning.projects.project_models import Project, next_object_id, require_type

FOLLOW = "follow"  # ``updated.via`` of a label that a follow changed
FORWARD = "forward"
BACKWARD = "backward"
DIRECTIONS = (FORWARD, BACKWARD)
FRAMES_DEFAULT = 20  # frames a follow takes after (or before) its keyframe unless asked otherwise
FRAMES_MAX = 100


@dataclass(frozen=True)
class FollowPlan:
    """What a follow reads.

    Attributes:
        track: the track.
        class_id: the class of the keyframe's object.
        keyframe: the keyframe's object as stored.
        frames: the image ids of the follow, the keyframe first, in the order the object is followed.
    """

    track: int
    class_id: str
    keyframe: JsonObject
    frames: tuple[str, ...]


@dataclass(frozen=True)
class FollowReport:
    """What writing a follow did.

    Attributes:
        written: the held objects written.
        frames: the frames whose label changed.
        skipped: the frames given an object that were left as they were (kept to measure, a person's object of
            the track, the class marked absent).
        failed: the frames that could not be written.
    """

    written: int
    frames: int
    skipped: int
    failed: int


def follow_frames(
    order: Sequence[str],
    objects: Mapping[str, Sequence[JsonObject]],
    track: int,
    kinds: frozenset[str],
    start: int,
    direction: str,
    count: int,
) -> tuple[str, ...]:
    """Give the frames of a follow: the keyframe, then up to ``count`` frames before the next keyframe.

    Args:
        order: the frames of the video in order.
        objects: the objects of the label of each frame.
        track: the track.
        kinds: the kinds of objects of the annotation type.
        start: the position of the keyframe in ``order``.
        direction: ``forward`` or ``backward``.
        count: the most frames after the keyframe.

    Returns:
        The image ids, the keyframe first.
    """
    step = 1 if direction == FORWARD else -1
    stops = {position for position, _item in keyframes(order, objects, track, kinds)}
    frames = [order[start]]
    position = start + step
    while 0 <= position < len(order) and position not in stops and len(frames) <= count:
        frames.append(order[position])
        position += step
    return tuple(frames)


def followed_object(
    current: LabelRecord, kinds: frozenset[str], plan: FollowPlan, mask: Mask, stamp: str
) -> tuple[JsonObject, tuple[str, bytes] | None]:
    """Build the held object a follow puts on a frame.

    Args:
        current: the label of the frame.
        kinds: the kinds of objects of the annotation type.
        plan: the follow.
        mask: where the model sees the object, ``(height, width)`` with a pixel set.
        stamp: the time of the write.

    Returns:
        The object, and the mask file to write (name and bytes; None for a box).
    """
    object_id = next_object_id({str(item.get("id")) for item in current.objects})
    bbox, area = mask_extent(mask)
    if BOX in kinds:
        x, y, width, height = bbox
        made = box_json(object_id, plan.class_id, (x, y, width, height), HUMAN, stamp, track=plan.track)
        return with_track(made, plan.track, interpolated=True), None
    name = mask_name(object_id, mask)
    made = {
        "id": object_id,
        "kind": MASK,
        "class": plan.class_id,
        "png": relative_path(current.image_id, name),
        "bbox": bbox,
        "area": area,
        "source": HUMAN,
        "at": stamp,
    }
    return with_track(made, plan.track, interpolated=True), (name, encode_png(mask))


def with_followed(
    current: LabelRecord, kinds: frozenset[str], track: int, made: JsonObject | None, stamp: str
) -> tuple[LabelRecord | None, int]:
    """Take away the held objects of a track from a label and put the followed one in.

    Args:
        current: the label of the frame.
        kinds: the kinds of objects of the annotation type.
        track: the track.
        made: the held object to put, or None for none.
        stamp: the time of the write.

    Returns:
        The new label (None when it is left as it is) and the number of objects put (0 or 1).
    """
    if current.reference is not None and current.reference.seen_at is None:
        return None, 0
    mine = [item for item in current.objects if item.get("kind") in kinds and track_of(item) == track]
    if any(not is_interpolated(item) for item in mine) or made is None:
        return None, 0
    if made.get("class") in current.absent:
        return None, 0
    kept = [item for item in current.objects if item not in mine]
    taken = {str(item.get("id")) for item in kept}
    if str(made.get("id")) in taken:  # a person added an object with that id since the follow read the label
        made = {**made, "id": next_object_id(taken)}
    changed = replace(
        current,
        rev=current.rev + 1,
        objects=(*kept, made),
        updated=stamp_of(HUMAN, stamp, FOLLOW),
    )
    return changed, 1


def followed_change(
    project: Project,
    _record: ImageRecord,
    current: LabelRecord,
    *,
    annotation_type: str,
    kinds: frozenset[str],
    plan: FollowPlan,
    made: Mapping[str, JsonObject],
    stamp: str,
) -> tuple[LabelRecord | None, int]:
    """Write one frame of a follow (a ``BulkChange`` of ``write_follow``).

    Args:
        project: the project.
        _record: the image (not needed).
        current: its label in the annotation type.
        annotation_type: the annotation type.
        kinds: the kinds of objects of the annotation type.
        plan: the follow.
        made: the held object of each frame, by image id.
        stamp: the time of the write.

    Returns:
        The new label (None when nothing changes) and the number of objects put.

    Raises:
        ClassNotFound: if the class was deleted meanwhile.
    """
    find(project, plan.class_id, annotation_type)
    return with_followed(current, kinds, plan.track, made.get(current.image_id), stamp)


class FollowLabels(TrackLabels):
    """Following an object of a track through the frames of its video: the plan and the write."""

    def follow_plan(
        self,
        project_id: str,
        video: str,
        track: int,
        image_id: str,
        *,
        annotation_type: str,
        direction: str = FORWARD,
        count: int = FRAMES_DEFAULT,
    ) -> FollowPlan:
        """Find the keyframe's object and the frames a follow reads (see the module).

        Args:
            project_id: the project id.
            video: the id of the video.
            track: the track.
            image_id: the keyframe.
            annotation_type: the annotation type; its label must be a set of objects.
            direction: ``forward`` or ``backward``.
            count: the most frames after the keyframe.

        Returns:
            The plan; its ``frames`` hold the keyframe alone when there is nothing to follow into.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            TypeNotAvailable: if the annotation type labels the class of the whole image.
            InvalidRequest: ``image_id`` when the image is not a frame of the video or the track has no
                object of a person on it; ``direction`` when it is neither way.
        """
        require_type(self.projects.get(project_id), annotation_type)
        kinds = ensure_object_type(annotation_type)
        if direction not in DIRECTIONS:
            raise InvalidRequest("direction")
        order = video_frames(self.images.active(project_id), video)
        if image_id not in order:
            raise InvalidRequest("image_id")
        objects = self._video_objects(project_id, order, annotation_type)
        keyframe = next(
            (
                item
                for item in objects.get(image_id, ())
                if item.get("kind") in kinds and track_of(item) == track and not is_interpolated(item)
            ),
            None,
        )
        if keyframe is None:
            raise InvalidRequest("image_id")
        frames = follow_frames(order, objects, track, kinds, order.index(image_id), direction, count)
        return FollowPlan(track, str(keyframe["class"]), keyframe, frames)

    def write_follow(
        self, project_id: str, plan: FollowPlan, masks: Mapping[str, Mask], *, annotation_type: str
    ) -> FollowReport:
        """Put the held objects of a follow on its frames.

        Args:
            project_id: the project id.
            plan: the follow.
            masks: where the model sees the object on each frame it still sees it, by image id.
            annotation_type: the annotation type.

        Returns:
            What was written.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            TypeNotAvailable: if the annotation type labels the class of the whole image.
        """
        require_type(self.projects.get(project_id), annotation_type)
        kinds = ensure_object_type(annotation_type)
        stamp = utc_now()
        folder = self.projects.path_of(project_id)
        made: dict[str, JsonObject] = {}
        for image_id, mask in masks.items():
            if not mask.any():
                continue
            current = self.get(project_id, image_id, annotation_type=annotation_type)
            item, written = followed_object(current, kinds, plan, mask, stamp)
            if written is not None:
                write_mask(folder, image_id, written[0], written[1])
            made[image_id] = item
        change = partial(
            followed_change,
            annotation_type=annotation_type,
            kinds=kinds,
            plan=plan,
            made=made,
            stamp=stamp,
        )
        report = self._bulk(project_id, annotation_type, list(made), change, unchanged_updated=False)
        return FollowReport(report.boxes, len(report.updated), len(made) - report.boxes, len(report.failed))
