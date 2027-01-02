"""Tracks of the suggestions of a model on the frames of a video, linked by greedy IoU.

A version guesses each frame of a video apart from the others, so its suggestions carry no identity. Linking
gives the suggested boxes and masks of a video a ``track`` (``boxes.TRACK``), so accepting one keeps the
identity of the object across frames (``boxes.review``, ``shapes.mask_answer``):

- The frames are those of the video in order (``image_records.frames_of``: the active frames by frame number,
  so a frame left out of the project does not cut a track).
- On each pair of consecutive frames, the suggestions of kind ``box`` and ``mask`` of a frame are matched to
  what the frame before holds: its suggestions (with the track linking gave them) and its objects that have
  a track (a person's, or a suggestion accepted before). Every pair of the same class with an IoU of at
  least ``LINK_IOU`` is a candidate; the pairs are taken highest IoU first and each side is used once, so a
  track never holds two objects of a frame. A track an object of the frame already holds is never given to
  one of its suggestions.
- A suggestion matched takes the track of what it matched; one left over starts a track, numbered after
  every track the objects of the video hold, so it never takes the number of a person's track.
- A second pass, from the end of the video, keeps the identity on the other side of a person's keyframe: a
  suggestion whose track a suggestion started is matched the same way to the tracked objects of the frame
  after it, and its whole track takes the track it matched, unless that track is already held on one of
  its frames.

Regions (the pixels of a class in a semantic type) are not objects and get no track. Linking writes only the
suggestions: ``rev``, the objects and the rejected suggestions of a label never change.

``LINK_IOU`` is 0.3: the frames kept from a video are usually one per second, so an object moves a lot
between two of them, and the IoU of 0.5 a measure matches with would cut the track of anything that moves;
0.3 is the least overlap SORT asks of a detection to join a track, and the class must be the same too.
Links go only between consecutive frames: with no motion model, the same object two frames apart often
overlaps too little (a car under 0.2) while another object may overlap more, so a frame where the model
sees nothing ends the track.
"""

from collections.abc import Collection, Mapping, Sequence
from dataclasses import replace

from continuous_learning.core.storage import JsonObject
from continuous_learning.labeling.boxes.boxes import BOX, TRACK, track_of
from continuous_learning.labeling.boxes.review import box_iou
from continuous_learning.labeling.boxes.tracks import TrackLabels
from continuous_learning.labeling.classes.filters import ensure_object_type
from continuous_learning.labeling.classes.records import LabelRecord
from continuous_learning.labeling.shapes.shapes import MASK, POLYGON
from continuous_learning.projects.image_records import frames_of
from continuous_learning.projects.project_models import DETECTION, require_type

LINK_IOU = 0.3  # the least IoU that links a suggestion to what the frame before holds (see the module)
LINKED_KINDS: frozenset[str] = frozenset({BOX, MASK})  # the kinds of suggestion that get a track

Held = tuple[int, JsonObject]  # a track and what holds it on a frame
Plan = dict[str, dict[str, int]]  # the track of each suggestion, by image id then suggestion id


def extent_of(item: Mapping[str, object]) -> list[float] | None:
    """Give the box around an object or a suggestion.

    Args:
        item: a box or a mask (``bbox``), or a polygon (``points``).

    Returns:
        Relative ``[x, y, width, height]``, or None when the item has no geometry to read.
    """
    bbox = item.get("bbox")
    if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
        return [float(value) for value in bbox]
    points = item.get("points")
    if item.get("kind") != POLYGON or not isinstance(points, list) or not points:
        return None
    xs = [float(point[0]) for point in points]
    ys = [float(point[1]) for point in points]
    return [min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)]


def linkable(item: Mapping[str, object]) -> bool:
    """Tell whether a suggestion gets a track.

    Args:
        item: a suggestion.

    Returns:
        True for a suggested box or mask with a box around it.
    """
    return item.get("kind") in LINKED_KINDS and extent_of(item) is not None


def tracked_objects(objects: Sequence[JsonObject]) -> list[Held]:
    """Give the objects of a frame that hold a track.

    Args:
        objects: the objects of the label of the frame.

    Returns:
        ``(track, object)`` of each object with a track and a box around it, in order.
    """
    found: list[Held] = []
    for item in objects:
        track = track_of(item)
        if track is not None and extent_of(item) is not None:
            found.append((track, item))
    return found


def frame_links(before: Sequence[Held], now: Sequence[JsonObject], held: Collection[int]) -> dict[int, int]:
    """Match the suggestions of a frame to what the frame before holds, by greedy IoU.

    Args:
        before: ``(track, item)`` of the frame before: its linked suggestions and its tracked objects.
        now: the suggestions of the frame to link.
        held: the tracks the objects of the frame already hold.

    Returns:
        The track each matched suggestion takes, by its position in ``now``.
    """
    pairs: list[tuple[float, int, int]] = []
    for first, (_track, old) in enumerate(before):
        for second, new in enumerate(now):
            old_box, new_box = extent_of(old), extent_of(new)
            if old_box is None or new_box is None or old.get("class") != new.get("class"):
                continue
            overlap = box_iou(old_box, new_box)
            if overlap >= LINK_IOU:
                pairs.append((-overlap, first, second))
    used: set[int] = set()
    taken = set(held)
    found: dict[int, int] = {}
    for _overlap, first, second in sorted(pairs):
        track = before[first][0]
        if first in used or second in found or track in taken:
            continue
        used.add(first)
        taken.add(track)
        found[second] = track
    return found


def link_plan(order: Sequence[str], labels: Mapping[str, LabelRecord]) -> Plan:
    """Give every suggested box and mask of a video its track (see the module).

    Args:
        order: the frames of the video in order.
        labels: the label of each frame that has objects or suggestions (a frame may be missing).

    Returns:
        The track of each suggestion that gets one, by image id then suggestion id; tracks a suggestion
        started are numbered in the order they start and keep their numbers when another track replaces one.
    """
    taken = [track for label in labels.values() for track, _item in tracked_objects(label.objects)]
    first = next_track = max(taken, default=0) + 1
    plan: Plan = {}
    before: list[Held] = []
    for image_id in order:
        label = labels.get(image_id)
        if label is None:
            before = []
            continue
        objects = tracked_objects(label.objects)
        now = [item for item in label.suggestions if linkable(item)]
        matched = frame_links(before, now, {track for track, _item in objects})
        tracks: dict[str, int] = {}
        for position, item in enumerate(now):
            track = matched.get(position)
            if track is None:
                track, next_track = next_track, next_track + 1
            tracks[str(item.get("id"))] = track
        if tracks:
            plan[image_id] = tracks
        before = [*objects, *((tracks[str(item.get("id"))], item) for item in now)]
    link_back(order, labels, plan, first)
    return plan


def holders(plan: Plan, labels: Mapping[str, LabelRecord], image_id: str) -> set[int]:
    """Give the tracks held on a frame, by its tracked objects and its linked suggestions.

    Args:
        plan: the track of each suggestion, by image id then suggestion id.
        labels: the label of each frame that has one.
        image_id: the frame.

    Returns:
        The tracks of the frame.
    """
    label = labels.get(image_id)
    objects = {track for track, _item in tracked_objects(label.objects)} if label is not None else set()
    return objects | set(plan.get(image_id, {}).values())


def retrack(plan: Plan, labels: Mapping[str, LabelRecord], old: int, new: int) -> bool:
    """Give every suggestion of a track another track, unless that one is already held on one of its frames.

    Args:
        plan: the track of each suggestion, changed in place.
        labels: the label of each frame that has one.
        old: the track to replace.
        new: the track it becomes.

    Returns:
        True when the track was replaced.
    """
    frames = [image_id for image_id, tracks in plan.items() if old in tracks.values()]
    if any(new in holders(plan, labels, image_id) for image_id in frames):
        return False
    for image_id in frames:
        plan[image_id] = {key: new if track == old else track for key, track in plan[image_id].items()}
    return True


def link_back(order: Sequence[str], labels: Mapping[str, LabelRecord], plan: Plan, first: int) -> None:
    """Give a track a suggestion started the track of what the frame after holds (see the module).

    Args:
        order: the frames of the video in order.
        labels: the label of each frame that has one.
        plan: the track of each suggestion after the first pass, changed in place.
        first: the first track a suggestion started; the ones below are the tracks of objects.
    """
    for image_id, after in zip(reversed(order[:-1]), reversed(order[1:]), strict=True):
        label, following = labels.get(image_id), labels.get(after)
        tracks = plan.get(image_id, {})
        if label is None or following is None or not tracks:
            continue
        now = [item for item in label.suggestions if tracks.get(str(item.get("id")), 0) >= first]
        held = {track for track, _item in tracked_objects(label.objects)}
        for position, track in sorted(frame_links(tracked_objects(following.objects), now, held).items()):
            retrack(plan, labels, plan[image_id][str(now[position].get("id"))], track)


def with_tracks(suggestions: Sequence[JsonObject], tracks: Mapping[str, int]) -> tuple[JsonObject, ...]:
    """Give the suggestions of a frame their tracks.

    Args:
        suggestions: the suggestions of the label.
        tracks: the track of each suggestion that gets one, by suggestion id.

    Returns:
        The suggestions in the same order; one that is not in ``tracks`` keeps no track.
    """
    out: list[JsonObject] = []
    for item in suggestions:
        track = tracks.get(str(item.get("id")))
        plain = {key: value for key, value in item.items() if key != TRACK}
        out.append(plain if track is None else {**plain, TRACK: track})
    return tuple(out)


def without_tracks(suggestions: Sequence[JsonObject]) -> tuple[JsonObject, ...]:
    """Give the suggestions of a frame as a version wrote them, before linking.

    Args:
        suggestions: the suggestions of the label.

    Returns:
        The suggestions without their tracks, in the same order.
    """
    return with_tracks(suggestions, {})


class SuggestionTracks(TrackLabels):
    """The tracks of the suggestions of a model on the frames of the videos of a project."""

    def link_suggestion_tracks(self, project_id: str, *, annotation_type: str = DETECTION) -> int:
        """Link the suggested boxes and masks of every video of a project into tracks (see the module).

        Each frame whose tracks change is one write under the lock of the project; a suggestion answered or
        replaced since the plan was made is left as it is now.

        Args:
            project_id: the project id.
            annotation_type: the annotation type; its label must be a set of objects.

        Returns:
            How many frames had the tracks of their suggestions changed.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            TypeNotAvailable: if the annotation type labels the class of the whole image.
            DamagedFile: if a label file cannot be read.
            WriteFailed: if a file stays locked by another program.
        """
        require_type(self.projects.get(project_id), annotation_type)
        ensure_object_type(annotation_type)
        records = self.images.active(project_id)
        videos = sorted({record.video.video for record in records.values() if record.video is not None})
        changed = 0
        for video in videos:
            order = frames_of(records, video)
            labels = self._video_labels(project_id, order, annotation_type)
            for image_id, tracks in link_plan(order, labels).items():
                if with_tracks(labels[image_id].suggestions, tracks) != labels[image_id].suggestions:
                    changed += self._put_tracks(
                        project_id, image_id, labels[image_id], tracks, annotation_type
                    )
        return changed

    def _put_tracks(
        self,
        project_id: str,
        image_id: str,
        seen: LabelRecord,
        tracks: Mapping[str, int],
        annotation_type: str,
    ) -> int:
        """Write the tracks of the suggestions of one frame, unless they changed since the plan was made.

        Args:
            project_id: the project id.
            image_id: the image id.
            seen: the label the plan was made from.
            tracks: the track of each suggestion, by suggestion id.
            annotation_type: the annotation type.

        Returns:
            1 when the frame was written, else 0.
        """
        with self.projects.lock(project_id):
            stored = self._read(project_id, image_id)
            current = stored.record(annotation_type)
            if without_tracks(current.suggestions) != without_tracks(seen.suggestions):
                return 0
            linked = with_tracks(current.suggestions, tracks)
            if linked == current.suggestions:
                return 0
            self._store(project_id, stored.with_record(replace(current, suggestions=linked)), annotation_type)
            return 1
