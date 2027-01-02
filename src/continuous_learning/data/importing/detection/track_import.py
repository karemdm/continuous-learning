"""Import the tracks of a video (MOT, CVAT for video) back onto the frames the project holds of it.

A track file describes one video by its name and its frame count (``data/formats/track_files.py``). The
import does not add images: it finds the video of the project with that name (the file name it was imported
with, or only its stem) and, among those, the one whose active frames are as many as the file says; the
frames are then taken in the order of the video (``image_records.frames_of``), so the frame ``n`` of the file
is the ``n``-th frame of the video. Nothing is written, and no class is created, when no video has the name
(``TrackVideoNotFound``), none with the name has that frame count (``TrackVideoFrames``) or several have both
(``TrackVideoAmbiguous``).

1. **Preview** (``preview_tracks``, nothing is written): the video found, the tracks, boxes and held boxes of
   the file, the boxes the reader refused with the reason, the frames whose boxes the file replaces and, for
   each class name, its boxes and what to do with it (as the box import: an existing class, a new class or
   ignore it).
2. **Apply**: ``prepare_tracks`` reads the file again and creates the classes, then ``apply_tracks`` (the
   ``import_tracks`` job, ``track_job.py``) sets, a chunk of frames at a time, the boxes of each frame the
   file gives boxes as its label: ``human`` with ``via: import``, the track of each box kept, a box the file
   marks as held kept held (interpolated: not an example until a person confirms it), ``complete`` when the
   file lists every object of its frames (``complete``, the default). The boxes of a frame are replaced (a
   reference kept to measure moves into the label, as any box import that teaches); a frame the file gives no
   box (or only boxes of ignored names) is left as it is. The boxes are checked with the size of the frame as
   any import does (``boxes.clean_import``).

The result: ``video`` (id, name and frames, as in the preview), ``frames`` (``set``, ``replaced``, ``same``),
``boxes``, ``held``, ``tracks``, ``skipped`` (boxes of an ignored name), ``refused`` (a count per reason, the
reader's and the geometry's), ``failed`` (frames that could not be written), ``classes_created`` and
``cancelled`` (the frames written before a cancel keep their boxes).
"""

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import PurePath

from continuous_learning.core.errors_data import (
    BoxFormatUnknown,
    FileNotFound,
    TrackVideoAmbiguous,
    TrackVideoFrames,
    TrackVideoNotFound,
)
from continuous_learning.core.storage import JsonObject
from continuous_learning.core.system_folders import absolute_path
from continuous_learning.data.formats.boxes import CVAT_FILE
from continuous_learning.data.formats.cvat_video import scan_cvat_video
from continuous_learning.data.formats.mot import MOT_SEQINFO, scan_mot
from continuous_learning.data.formats.track_files import TrackBox, TrackScan
from continuous_learning.data.importing.classification.labeled_names import (
    NO_CLASS,
    Suggestion,
    normalize_name,
    suggest_class,
)
from continuous_learning.data.importing.classification.labeled_plan import (
    ClassChoice,
    resolve_choices,
)
from continuous_learning.data.importing.video_ingest import project_videos
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.boxes.boxes import BoxInput, clean_import
from continuous_learning.labeling.classes.constants import HUMAN, IMPORT, REPLACED, SAME, SET
from continuous_learning.labeling.classes.filters import ensure_box_type
from continuous_learning.labeling.classes.store import BULK_CHUNK
from continuous_learning.labeling.classes.summaries import ImportedBoxes, ObjectImport
from continuous_learning.labeling.labels import Labels
from continuous_learning.projects.classes import Classes
from continuous_learning.projects.image_records import ImageRecord, frames_of
from continuous_learning.projects.project_models import DETECTION, require_type

FAILED = "failed"  # the key of the frames that could not be written


@dataclass(frozen=True)
class TrackTarget:
    """The video of the project a track file goes onto.

    Attributes:
        video: its id.
        name: the name it was imported with.
        frames: its active frames, in the order of the video.
    """

    video: str
    name: str
    frames: list[str]


@dataclass(frozen=True)
class TrackName:
    """A class name of a track file.

    Attributes:
        name: the name.
        boxes: its boxes in the file.
        suggestion: what to do with it (an existing class, a new one).
    """

    name: str
    boxes: int
    suggestion: Suggestion


@dataclass(frozen=True)
class TrackPreview:
    """What an import of a track file would do (see the module).

    Attributes:
        format: ``mot`` or ``cvat_video``.
        target: the video of the project.
        tracks: the tracks of the file.
        boxes: its boxes.
        held: its held boxes.
        refused: the boxes the reader refused, by reason.
        names: the class names with their boxes and a suggestion.
        replaced: frames whose boxes the file replaces (they have boxes now).
    """

    format: str
    target: TrackTarget
    tracks: int
    boxes: int
    held: int
    refused: dict[str, int]
    names: list[TrackName] = field(default_factory=list)
    replaced: int = 0


def read_track_file(path: str) -> TrackScan:
    """Read a track file from what the person chose.

    Args:
        path: as typed, a full path: a CVAT for video XML, the folder of an export that holds
            ``annotations.xml``, a MOT ``gt.txt``, its ``gt`` folder, its ``seqinfo.ini`` or the sequence.

    Returns:
        What the file holds.

    Raises:
        FolderNotAbsolute: if it is not a full path.
        FileNotFound: if it does not exist.
        BoxFormatUnknown: if it is neither (a file that is not ``.xml``, ``.txt`` or ``.ini``).
        BoxFileNotReadable: if the file cannot be read or is not of the format.
        BoxFileUnsafe: if an XML declares a DOCTYPE or an entity.
        BoxFileUnsupported: if the XML is CVAT for images.
        TrackFileIncomplete: if the file does not say how many frames the video has.
    """
    found = absolute_path(path)
    if not found.exists():
        raise FileNotFound(path)
    if found.is_dir():
        exported = found / CVAT_FILE
        return scan_cvat_video(exported) if exported.is_file() else scan_mot(found)
    suffix = found.suffix.lower()
    if suffix == ".xml":
        return scan_cvat_video(found)
    if found.name.lower() == MOT_SEQINFO:
        return scan_mot(found.parent)
    if suffix == ".txt":
        return scan_mot(found)
    raise BoxFormatUnknown(path)


def _same_name(kept: str, wanted: str) -> bool:
    """Tell whether the name of a video of the project is the name a track file gives.

    Args:
        kept: the name the video was imported with.
        wanted: the name of the file.

    Returns:
        True when they are equal, or their stems are, ignoring case.
    """
    one, other = PurePath(kept.replace("\\", "/")), PurePath(wanted.replace("\\", "/"))
    return one.name.casefold() == other.name.casefold() or one.stem.casefold() == other.stem.casefold()


def match_video(images: Images, project_id: str, scan: TrackScan) -> TrackTarget:
    """Find the video of the project a track file describes.

    Args:
        images: the image store.
        project_id: the project id.
        scan: the file read.

    Returns:
        The video with the name and the frame count of the file.

    Raises:
        ProjectNotFound: if there is no such project.
        TrackVideoNotFound: if no video with active frames has the name.
        TrackVideoFrames: if none with the name has the frame count of the file.
        TrackVideoAmbiguous: if several have both.
    """
    records = images.active(project_id)
    kept = project_videos(images.projects.path_of(project_id))
    named = [
        TrackTarget(video, str(data.get("name") or video), frames_of(records, video))
        for video, data in kept.items()
        if _same_name(str(data.get("name") or video), scan.video)
    ]
    named = [target for target in named if target.frames]
    if not named:
        raise TrackVideoNotFound(scan.video)
    fitting = [target for target in named if len(target.frames) == scan.frames]
    if not fitting:
        raise TrackVideoFrames(scan.video, scan.frames, len(named[0].frames))
    if len(fitting) > 1:
        raise TrackVideoAmbiguous(scan.video)
    return fitting[0]


def preview_tracks(
    images: Images, labels: Labels, project_id: str, path: str, annotation_type: str = DETECTION
) -> TrackPreview:
    """Read a track file and say what importing it would do; nothing is written.

    Args:
        images: the image store.
        labels: the label store.
        project_id: the project id.
        path: the file or folder, as typed (see ``read_track_file``).
        annotation_type: the annotation type of boxes the boxes go to.

    Returns:
        The preview.

    Raises:
        TypeNotFound: if the project does not have the annotation type.
        TypeNotAvailable: if its label is not a set of boxes.
        The errors of ``read_track_file`` and ``match_video``.
    """
    project = images.projects.get(project_id)
    require_type(project, annotation_type)
    ensure_box_type(annotation_type)
    scan = read_track_file(path)
    target = match_video(images, project_id, scan)
    classes = project.classes_of(annotation_type)
    names = [
        TrackName(name, count, suggest_class(classes, name, name)) for name, count in scan.name_counts.items()
    ]
    replaced = sum(
        bool(labels.get(project_id, target.frames[position], annotation_type=annotation_type).objects)
        for position in scan.boxes
    )
    held = sum(box.held and box.track is not None for boxes in scan.boxes.values() for box in boxes)
    return TrackPreview(
        scan.format, target, len(scan.tracks), scan.box_count, held, scan.refused, names, replaced
    )


def frame_boxes(
    found: Sequence[TrackBox], record: ImageRecord, scan: TrackScan, by_name: dict[str, str | None]
) -> tuple[list[BoxInput], int, list[str]]:
    """Turn the boxes a track file gives a frame into boxes to import.

    Args:
        found: the boxes of the frame in the file, in pixels.
        record: the frame.
        scan: the file read (its size, when it gives one, is the size of the pixels).
        by_name: the class of each normalized name (None for an ignored one).

    Returns:
        The boxes kept (clamped to the frame), the number of boxes of an ignored name and the reason of each
        box refused by its geometry.
    """
    width, height = scan.size or (record.width, record.height)
    wanted: list[BoxInput] = []
    skipped = 0
    for box in found:
        class_id = by_name.get(normalize_name(box.name))
        if class_id is None or class_id == NO_CLASS:
            skipped += 1
            continue
        left, top, box_width, box_height = box.box
        relative = (left / width, top / height, box_width / width, box_height / height)
        wanted.append(
            BoxInput(
                None, class_id, relative, HUMAN, IMPORT, box.flags, track=box.track, interpolated=box.held
            )
        )
    kept, refused = clean_import(wanted, record.width, record.height)
    return kept, skipped, [code for _, code in refused]


@dataclass(frozen=True)
class TrackPlan:
    """What an import of a track file writes, once its classes exist.

    Attributes:
        project_id: the project.
        annotation_type: the annotation type of boxes the boxes go to.
        format: ``mot`` or ``cvat_video``.
        target: the video of the project.
        wanted: the boxes of each frame that gets some, in the order of the video.
        skipped: the boxes of an ignored name.
        refused: the boxes refused, by reason (the reader's and the geometry's).
        by_name: the class of each normalized name (None for an ignored one).
        created: the names of the classes made for this import.
    """

    project_id: str
    annotation_type: str
    format: str
    target: TrackTarget
    wanted: list[ObjectImport[BoxInput]]
    skipped: int
    refused: dict[str, int]
    by_name: dict[str, str | None]
    created: tuple[str, ...]


def plan_tracks(
    images: Images,
    project_id: str,
    path: str,
    by_name: dict[str, str | None],
    *,
    created: Sequence[str] = (),
    complete: bool = True,
    annotation_type: str = DETECTION,
) -> TrackPlan:
    """Read a track file and give the boxes it sets on each frame of its video, with classes already chosen.

    Args:
        images: the image store.
        project_id: the project id.
        path: the file or folder, as typed (see ``read_track_file``).
        by_name: the class of each normalized name of the file (None, or no entry, for an ignored one).
        created: the names of the classes made for this import.
        complete: True when the file lists every object of the frames it gives boxes: they are marked
            complete.
        annotation_type: the annotation type of boxes the boxes go to.

    Returns:
        The plan.

    Raises:
        The errors of ``read_track_file`` and ``match_video``.
    """
    scan = read_track_file(path)
    target = match_video(images, project_id, scan)
    records = images.active(project_id)
    skipped = 0
    refused: Counter[str] = Counter(scan.refused)
    wanted: list[ObjectImport[BoxInput]] = []
    for position in sorted(scan.boxes):
        image_id = target.frames[position]
        kept, ignored, codes = frame_boxes(scan.boxes[position], records[image_id], scan, by_name)
        skipped += ignored
        refused.update(codes)
        if kept:
            wanted.append(ObjectImport(image_id, tuple(kept), complete))
    return TrackPlan(
        project_id,
        annotation_type,
        scan.format,
        target,
        wanted,
        skipped,
        dict(refused),
        dict(by_name),
        tuple(created),
    )


def prepare_tracks(
    images: Images,
    classes: Classes,
    project_id: str,
    path: str,
    choices: Sequence[ClassChoice],
    *,
    complete: bool = True,
    annotation_type: str = DETECTION,
) -> TrackPlan:
    """Check a track file, create the classes its choices make and give what its import writes.

    The file is read and its video found before any class is created, so a refused import changes nothing.

    Args:
        images: the image store.
        classes: the classes of the workspace.
        project_id: the project id.
        path: the file or folder, as typed (see ``read_track_file``).
        choices: what to do with each class name of the file (a name without a choice is ignored).
        complete: True when the file lists every object of the frames it gives boxes: they are marked
            complete.
        annotation_type: the annotation type of boxes the boxes go to.

    Returns:
        The plan of the import (``apply_tracks`` writes it).

    Raises:
        ClassNotFound: if an ``existing`` choice names a class the annotation type does not have.
        NameEmpty: if a new class has an empty name.
        NameTooLong: if a new class has a name that is too long.
        The errors of ``preview_tracks``.
    """
    require_type(images.projects.get(project_id), annotation_type)
    ensure_box_type(annotation_type)
    scan = read_track_file(path)
    match_video(images, project_id, scan)
    found = {normalize_name(name) for name in scan.name_counts}
    resolved = resolve_choices(classes, project_id, choices, found, annotation_type, boxes=True)
    return plan_tracks(
        images,
        project_id,
        path,
        dict(resolved.by_name),
        created=resolved.created,
        complete=complete,
        annotation_type=annotation_type,
    )


def apply_tracks(
    labels: Labels,
    plan: TrackPlan,
    progress: Callable[[int, int], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> JsonObject:
    """Set the boxes of a track file on the frames of its video, a chunk of frames at a time.

    Args:
        labels: the label store.
        plan: what to write.
        progress: told the frames written and the frames in all after each chunk, or None.
        cancelled: asked before each chunk; True stops the import (what was written stays), or None.

    Returns:
        The result (see the module).
    """
    tally: Counter[str] = Counter()
    stopped = False
    total = len(plan.wanted)
    for start in range(0, total, BULK_CHUNK):
        if cancelled is not None and cancelled():
            stopped = True
            break
        batch = plan.wanted[start : start + BULK_CHUNK]
        answers = labels.import_box_batch(plan.project_id, batch, True, annotation_type=plan.annotation_type)
        for item in batch:
            _count(tally, item, answers[item.image_id])
        if progress is not None:
            progress(start + len(batch), total)
    target = plan.target
    return {
        "video": {"id": target.video, "name": target.name, "frames": len(target.frames)},
        "frames": {key: tally[key] for key in (SET, REPLACED, SAME)},
        "boxes": tally["boxes"],
        "held": tally["held"],
        "tracks": len({box.track for item in plan.wanted for box in item.objects if box.track is not None}),
        "skipped": plan.skipped,
        "refused": dict(plan.refused),
        FAILED: tally[FAILED],
        "classes_created": list(plan.created),
        "cancelled": stopped,
    }


def _count(tally: Counter[str], item: ObjectImport[BoxInput], answer: object) -> None:
    """Count what importing the boxes of one frame did.

    Args:
        tally: the counts of the import.
        item: the boxes of the frame.
        answer: what the label store answered (``ImportedBoxes``, or the error of the frame).
    """
    if not isinstance(answer, ImportedBoxes):
        tally[FAILED] += 1
        return
    tally[answer.outcome] += 1
    tally["boxes"] += len(item.objects)
    tally["held"] += sum(bool(box.interpolated and box.track) for box in item.objects)


def preview_json(preview: TrackPreview) -> JsonObject:
    """Give a preview as the JSON the API answers.

    Args:
        preview: the preview.

    Returns:
        ``format``, ``video`` (id, name, frames), ``tracks``, ``boxes``, ``held``, ``refused``, ``replaced``
        and ``names`` (``name``, ``boxes`` and ``suggestion``: ``action``, ``class_id``, ``name``).
    """
    target = preview.target
    return {
        "format": preview.format,
        "video": {"id": target.video, "name": target.name, "frames": len(target.frames)},
        "tracks": preview.tracks,
        "boxes": preview.boxes,
        "held": preview.held,
        "refused": preview.refused,
        "replaced": preview.replaced,
        "names": [
            {
                "name": item.name,
                "boxes": item.boxes,
                "suggestion": {
                    "action": item.suggestion.action,
                    "class_id": item.suggestion.class_id,
                    "name": item.suggestion.name,
                },
            }
            for item in preview.names
        ],
    }
