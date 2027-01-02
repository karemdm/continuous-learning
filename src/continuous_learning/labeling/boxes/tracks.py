"""Tracks of the boxes of a video: what each track holds and the boxes interpolation fills between keyframes.

A track is a number a person gives the boxes of one object on the frames of one video (``boxes.TRACK``). The
frames of a video are its active images in the order of their frame numbers (then the time, then the id). A
keyframe of a track is a box of that track that is not interpolated. Between two consecutive keyframes of the
same class, each frame in between gets one box whose ``[x, y, width, height]`` moves linearly from the first
keyframe to the second, marked ``interpolated`` (a suggestion: not an example until a person edits or
confirms it, see ``boxes.is_example``). Nothing is filled before the first keyframe or after the last one, nor
between two keyframes of different classes.

Filling a track again first takes away the interpolated boxes it has on every frame of the video, so moving,
deleting or adding a keyframe and filling again gives the boxes of the keyframes now. A frame kept to measure
(its reference not seen by a person) is never written, a frame where the class is marked absent gets no box,
and the boxes of a person are never touched.

The polygons and masks of a segmentation type carry tracks the same way (``labeling/shapes/shapes.py``), so
the summary of the tracks of a video covers them too; their held objects come from following an object with
a model, not from interpolation.
"""

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial
from itertools import pairwise

from continuous_learning.core.storage import JsonObject, utc_now
from continuous_learning.labeling.boxes.boxes import (
    BOX,
    BBox,
    box_json,
    is_interpolated,
    track_of,
    with_track,
)
from continuous_learning.labeling.classes.constants import DIGITS, HUMAN
from continuous_learning.labeling.classes.filters import ensure_box_type, ensure_object_type
from continuous_learning.labeling.classes.records import LabelRecord, stamp_of
from continuous_learning.labeling.classes.store import LabelStore
from continuous_learning.projects.classes import find
from continuous_learning.projects.image_records import ImageRecord, frames_of
from continuous_learning.projects.project_models import DETECTION, Project, next_object_id, require_type

INTERPOLATE = "interpolate"  # ``updated.via`` of a label that interpolation changed
BOXES = frozenset({BOX})  # the kinds interpolation fills

Fill = tuple[str, BBox]  # the class and the box interpolation gives a frame


@dataclass(frozen=True)
class TrackSummary:
    """What one track of a video holds.

    Attributes:
        track: the track number.
        class_id: the class of its first keyframe (of its first held object when it has no keyframe).
        keyframes: the frame numbers of its keyframes, in order.
        filled: the number of its held objects (interpolated boxes, followed polygons and masks).
    """

    track: int
    class_id: str
    keyframes: tuple[int, ...]
    filled: int


@dataclass(frozen=True)
class VideoTracks:
    """The tracks of a video and the number a new track takes.

    Attributes:
        tracks: the tracks, by number.
        next_track: one more than the highest track number of the objects and suggestions of the video (1 for
            a video without tracks).
    """

    tracks: tuple[TrackSummary, ...]
    next_track: int


@dataclass(frozen=True)
class TrackFill:
    """What filling a track did.

    Attributes:
        filled: the interpolated boxes written.
        frames: the frames whose label changed (filled, or an old interpolated box taken away).
        skipped: the frames between keyframes left without a box (kept to measure, class marked absent).
        failed: the frames that could not be written.
    """

    filled: int
    frames: int
    skipped: int
    failed: int


def between(first: Sequence[float], second: Sequence[float], share: float) -> BBox:
    """Give the box at a share of the way from one box to another.

    Args:
        first: ``[x, y, width, height]`` of the keyframe before.
        second: the same of the keyframe after.
        share: how far between them, from 0 (at ``first``) to 1 (at ``second``).

    Returns:
        The box, each value moved linearly and rounded to 1e-6.
    """
    x, y, w, h = (
        round(float(a) + (float(b) - float(a)) * share, DIGITS) for a, b in zip(first, second, strict=True)
    )
    return (x, y, w, h)


def keyframes(
    order: Sequence[str],
    objects: Mapping[str, Sequence[JsonObject]],
    track: int,
    kinds: Collection[str] = (BOX,),
) -> list[tuple[int, JsonObject]]:
    """Find the keyframes of a track: the first object of the track on each frame that is not interpolated.

    Args:
        order: the frames of the video in order.
        objects: the objects of the label of each frame (a frame without a label may be missing).
        track: the track.
        kinds: the kinds of objects that count (boxes by default).

    Returns:
        ``(position in order, object)`` of each keyframe, in order.
    """
    found: list[tuple[int, JsonObject]] = []
    for position, image_id in enumerate(order):
        box = next(
            (
                item
                for item in objects.get(image_id, ())
                if item.get("kind") in kinds and track_of(item) == track and not is_interpolated(item)
            ),
            None,
        )
        if box is not None:
            found.append((position, box))
    return found


def fill_plan(
    order: Sequence[str], objects: Mapping[str, Sequence[JsonObject]], track: int
) -> dict[str, Fill]:
    """Give the box interpolation puts on each frame between two consecutive keyframes of a track.

    Args:
        order: the frames of the video in order.
        objects: the objects of the label of each frame.
        track: the track.

    Returns:
        The class and the box of each frame to fill, by image id; two keyframes of different classes leave
        the frames between them out.
    """
    plan: dict[str, Fill] = {}
    for (start, first), (end, second) in pairwise(keyframes(order, objects, track)):
        if first.get("class") != second.get("class"):
            continue
        for position in range(start + 1, end):
            share = (position - start) / (end - start)
            plan[order[position]] = (str(first["class"]), between(first["bbox"], second["bbox"], share))
    return plan


def summaries(
    order: Sequence[str],
    objects: Mapping[str, Sequence[JsonObject]],
    records: Mapping[str, ImageRecord],
    kinds: Collection[str] = (BOX,),
) -> VideoTracks:
    """Sum up the tracks of a video.

    Args:
        order: the frames of the video in order.
        objects: the objects of the label of each frame.
        records: the images, by id (for the frame numbers).
        kinds: the kinds of objects that count (boxes by default).

    Returns:
        The tracks by number and the next free number.
    """
    found: dict[int, tuple[str, list[int], int]] = {}
    for image_id in order:
        frame = records[image_id].video
        for item in objects.get(image_id, ()):
            track = track_of(item)
            if item.get("kind") not in kinds or track is None or frame is None:
                continue
            class_id, frames, filled = found.get(track, ("", [], 0))
            if is_interpolated(item):
                found[track] = (class_id or str(item.get("class")), frames, filled + 1)
            else:
                found[track] = (
                    class_id if frames else str(item.get("class")),
                    [*frames, frame.frame],
                    filled,
                )
    tracks = tuple(
        TrackSummary(track, class_id, tuple(frames), filled)
        for track, (class_id, frames, filled) in sorted(found.items())
    )
    return VideoTracks(tracks, max(found, default=0) + 1)


def with_held(
    current: LabelRecord,
    kinds: Collection[str],
    track: int,
    make: Callable[[str], JsonObject] | None,
    stamp: str,
    via: str,
) -> tuple[LabelRecord | None, JsonObject | None]:
    """Take away the held objects of a track from a label and put a new one (or none) in.

    The one rule of interpolation and of following an object with a model: the label is left as it is when it
    is kept to measure (its reference not seen by a person) or when the track has an object of a person on it;
    otherwise every held object of the track goes, and the new one goes in unless its class is marked absent.

    Args:
        current: the label of the frame.
        kinds: the kinds of objects of the annotation type.
        track: the track.
        make: builds the held object from a free object id; None puts no object.
        stamp: the time of the write.
        via: the ``updated.via`` of the label (``interpolate`` or ``follow``).

    Returns:
        The new label (None when nothing changes) and the object put (None when none).
    """
    if current.reference is not None and current.reference.seen_at is None:
        return None, None
    mine = [item for item in current.objects if item.get("kind") in kinds and track_of(item) == track]
    if any(not is_interpolated(item) for item in mine):
        return None, None
    kept = [item for item in current.objects if item not in mine]
    made = None
    if make is not None:
        made = make(next_object_id({str(item.get("id")) for item in current.objects}))
        if made.get("class") in current.absent:
            made = None
    if not mine and made is None:
        return None, None
    objects = (*kept, made) if made is not None else tuple(kept)
    changed = replace(current, rev=current.rev + 1, objects=objects, updated=stamp_of(HUMAN, stamp, via))
    return changed, made


def held_box(fill: Fill, track: int, stamp: str, object_id: str) -> JsonObject:
    """Build the interpolated box of a track on a frame.

    Args:
        fill: the class and the box.
        track: the track.
        stamp: the time of the write.
        object_id: a free object id.

    Returns:
        The box, held.
    """
    box = box_json(object_id, fill[0], fill[1], HUMAN, stamp, track=track)
    return with_track(box, track, interpolated=True)


def filled_change(
    project: Project,
    _record: ImageRecord,
    current: LabelRecord,
    *,
    annotation_type: str,
    track: int,
    plan: Mapping[str, Fill],
    stamp: str,
) -> tuple[LabelRecord | None, int]:
    """Fill one frame of a track (a ``BulkChange`` of ``interpolate_track``).

    Args:
        project: the project.
        _record: the image (not needed).
        current: its label in the annotation type.
        annotation_type: the annotation type.
        track: the track.
        plan: the box of each frame to fill.
        stamp: the time of the write.

    Returns:
        The new label (None when nothing changes) and the number of boxes put.

    Raises:
        ClassNotFound: if the class was deleted meanwhile.
    """
    fill = plan.get(current.image_id)
    if fill is not None:
        find(project, fill[0], annotation_type)
    make = None if fill is None else partial(held_box, fill, track, stamp)
    changed, made = with_held(current, BOXES, track, make, stamp, INTERPOLATE)
    return changed, int(made is not None)


class TrackLabels(LabelStore):
    """The tracks of the objects of a video: reading them and filling the boxes between keyframes."""

    def video_tracks(self, project_id: str, video: str, *, annotation_type: str = DETECTION) -> VideoTracks:
        """Sum up the tracks of the objects of a video (boxes, or polygons and masks).

        Args:
            project_id: the project id.
            video: the id of the video.
            annotation_type: the annotation type; its label must be a set of objects.

        Returns:
            The tracks and the next free number, after the tracks of the suggestions of the video too (no
            track and 1 for a video the project does not have).

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            TypeNotAvailable: if the annotation type labels the class of the whole image.
        """
        require_type(self.projects.get(project_id), annotation_type)
        kinds = ensure_object_type(annotation_type)
        records = self.images.active(project_id)
        order = frames_of(records, video)
        labels = self._video_labels(project_id, order, annotation_type)
        objects = {image_id: label.objects for image_id, label in labels.items() if label.objects}
        found = summaries(order, objects, records, kinds)
        suggested = [
            track
            for label in labels.values()
            for item in label.suggestions
            if (track := track_of(item)) is not None
        ]
        return replace(found, next_track=max(found.next_track, max(suggested, default=0) + 1))

    def interpolate_track(
        self, project_id: str, video: str, track: int, *, annotation_type: str = DETECTION
    ) -> TrackFill:
        """Fill the frames between the keyframes of a track with interpolated boxes (see the module).

        Args:
            project_id: the project id.
            video: the id of the video.
            track: the track.
            annotation_type: the annotation type; its label must be a set of boxes.

        Returns:
            What was filled; nothing for a track with fewer than two keyframes of a class (its old
            interpolated boxes still go).

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            TypeNotAvailable: if the label of the annotation type is not a set of boxes.
        """
        require_type(self.projects.get(project_id), annotation_type)
        ensure_box_type(annotation_type)
        order = frames_of(self.images.active(project_id), video)
        objects = self._video_objects(project_id, order, annotation_type)
        plan = fill_plan(order, objects, track)
        touched = [
            image_id
            for image_id in order
            if image_id in plan
            or any(track_of(item) == track and is_interpolated(item) for item in objects.get(image_id, ()))
        ]
        change = partial(
            filled_change, annotation_type=annotation_type, track=track, plan=plan, stamp=utc_now()
        )
        report = self._bulk(project_id, annotation_type, touched, change, unchanged_updated=False)
        return TrackFill(report.boxes, len(report.updated), len(plan) - report.boxes, len(report.failed))

    def _video_labels(
        self, project_id: str, order: Sequence[str], annotation_type: str
    ) -> dict[str, LabelRecord]:
        """Read the labels of the frames of a video that have objects or suggestions.

        Args:
            project_id: the project id.
            order: the frames of the video.
            annotation_type: the annotation type.

        Returns:
            The label of each frame that has any, by image id.
        """
        entries = self._index(project_id, annotation_type).entries
        found: dict[str, LabelRecord] = {}
        for image_id in order:
            entry = entries.get(image_id)
            if entry is None or (entry.objects == 0 and entry.suggested is None):
                continue
            current = self._peek(project_id, image_id, annotation_type)
            if current is not None and (current.objects or current.suggestions):
                found[image_id] = current
        return found

    def _video_objects(
        self, project_id: str, order: Sequence[str], annotation_type: str
    ) -> dict[str, tuple[JsonObject, ...]]:
        """Read the objects of the labelled frames of a video.

        Args:
            project_id: the project id.
            order: the frames of the video.
            annotation_type: the annotation type.

        Returns:
            The objects of each frame that has any, by image id.
        """
        labels = self._video_labels(project_id, order, annotation_type)
        return {image_id: label.objects for image_id, label in labels.items() if label.objects}
