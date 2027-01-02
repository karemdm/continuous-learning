"""Following one object of a track through the frames of its video: what may be followed and what it writes.

A person picks an object of a track on a frame of a video (its keyframe: a box, a polygon or a mask that is
not held) and a model follows it forward or backward through the next frames (``ml/video/propagate.py``). The
frames of the follow are those of the video in order (``image_records.frames_of``) after or before the
keyframe, at most the number asked for, and never past the next keyframe of the same track: a person's object
is where the follow ends.

Each frame where the model still sees the object gets one object of the keyframe's class and track, held
(``interpolated: true``): a mask in a type of polygons and masks, the box around the mask in a type of boxes.
Every frame of the follow goes through the rule of interpolation (``tracks.with_held``): the held objects the
track had on the frame go first, also where the model no longer sees the object, a frame kept to measure (its
reference not seen by a person) and a frame where the track has a person's object are never written, and a
frame where the class is marked absent gets no object. The file of a mask is written only for a frame whose
label takes it.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from continuous_learning.core.errors_labels import InvalidRequest
from continuous_learning.core.storage import JsonObject, utc_now
from continuous_learning.labeling.boxes.boxes import (
    BOX,
    box_json,
    is_interpolated,
    track_of,
    with_track,
)
from continuous_learning.labeling.boxes.tracks import TrackLabels, keyframes, with_held
from continuous_learning.labeling.classes.constants import HUMAN
from continuous_learning.labeling.classes.filters import ensure_object_type
from continuous_learning.labeling.classes.records import LabelRecord
from continuous_learning.labeling.shapes.geometry import Mask
from continuous_learning.labeling.shapes.mask_files import relative_path, write_mask
from continuous_learning.labeling.shapes.mask_pixels import encode_png, mask_extent, mask_name
from continuous_learning.labeling.shapes.shapes import MASK
from continuous_learning.projects.classes import find
from continuous_learning.projects.image_records import ImageRecord, frames_of
from continuous_learning.projects.project_models import Project, require_type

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


@dataclass(frozen=True)
class Seen:
    """Where the model sees the followed object on one frame, measured before the labels are read.

    Attributes:
        mask: its pixels, ``(height, width)`` with a pixel set.
        bbox: the box around them, ``[x, y, width, height]`` relative to the image.
        area: the share of the image they cover.
        png: the PNG of the mask for a type of polygons and masks; None for a type of boxes.
    """

    mask: Mask
    bbox: list[float]
    area: float
    png: bytes | None


def seen_on(mask: Mask, kinds: frozenset[str]) -> Seen:
    """Measure where the model sees the object on a frame.

    Args:
        mask: the pixels, with at least one set.
        kinds: the kinds of objects of the annotation type.

    Returns:
        The box, the area and, unless the type is of boxes, the PNG.
    """
    bbox, area = mask_extent(mask)
    return Seen(mask, bbox, area, None if BOX in kinds else encode_png(mask))


def followed_object(image_id: str, plan: FollowPlan, seen: Seen, stamp: str, object_id: str) -> JsonObject:
    """Build the held object a follow puts on a frame.

    Args:
        image_id: the frame.
        plan: the follow.
        seen: where the model sees the object there.
        stamp: the time of the write.
        object_id: a free object id of the frame.

    Returns:
        The object: a box for a type of boxes, else a mask (whose file is named after ``object_id``).
    """
    if seen.png is None:
        x, y, width, height = seen.bbox
        made = box_json(object_id, plan.class_id, (x, y, width, height), HUMAN, stamp, track=plan.track)
        return with_track(made, plan.track, interpolated=True)
    made = {
        "id": object_id,
        "kind": MASK,
        "class": plan.class_id,
        "png": relative_path(image_id, mask_name(object_id, seen.mask)),
        "bbox": seen.bbox,
        "area": seen.area,
        "source": HUMAN,
        "at": stamp,
    }
    return with_track(made, plan.track, interpolated=True)


def followed_change(
    project: Project,
    _record: ImageRecord,
    current: LabelRecord,
    *,
    annotation_type: str,
    kinds: frozenset[str],
    plan: FollowPlan,
    seen: Mapping[str, Seen],
    folder: Path,
    stamp: str,
) -> tuple[LabelRecord | None, int]:
    """Write one frame of a follow (a ``BulkChange`` of ``write_follow``), and the file of its mask.

    Args:
        project: the project.
        _record: the image (not needed).
        current: its label in the annotation type.
        annotation_type: the annotation type.
        kinds: the kinds of objects of the annotation type.
        plan: the follow.
        seen: where the model sees the object on each frame it still sees it, by image id.
        folder: the folder of the project (where the masks go).
        stamp: the time of the write.

    Returns:
        The new label (None when nothing changes) and the number of objects put (0 or 1).

    Raises:
        ClassNotFound: if the class was deleted meanwhile.
        DiskFull: if the disk has no space left for the mask.
        WriteFailed: if the file of the mask stays locked by another program.
    """
    find(project, plan.class_id, annotation_type)
    found = seen.get(current.image_id)
    make = None if found is None else partial(followed_object, current.image_id, plan, found, stamp)
    changed, made = with_held(current, kinds, plan.track, make, stamp, FOLLOW)
    if made is not None and found is not None and found.png is not None:
        name = str(made["png"]).rsplit("/", 1)[-1]
        write_mask(folder, current.image_id, name, found.png)
    return changed, int(made is not None)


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
        order = frames_of(self.images.active(project_id), video)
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
        seen = {image_id: seen_on(mask, kinds) for image_id, mask in masks.items() if mask.any()}
        change = partial(
            followed_change,
            annotation_type=annotation_type,
            kinds=kinds,
            plan=plan,
            seen=seen,
            folder=self.projects.path_of(project_id),
            stamp=utc_now(),
        )
        report = self._bulk(project_id, annotation_type, plan.frames[1:], change, unchanged_updated=False)
        return FollowReport(report.boxes, len(report.updated), len(seen) - report.boxes, len(report.failed))
