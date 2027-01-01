"""Routes of the import of the tracks of a video (MOT, CVAT for video): a preview (dry run) and the apply.

The preview (``/labeled-import/tracks/preview``) reads the file and finds the video of the project it
describes (same name, same frame count) but writes nothing; the apply (``/labeled-import/tracks``) creates the
new classes and sets the boxes of the frames at once, as drawing a track does: no image is added, so no job is
queued (``data/importing/detection/track_import.py``).
"""

from fastapi import APIRouter
from pydantic import BaseModel, Field

from continuous_learning.core.system_folders import absolute_path, ensure_confirmed, ensure_outside_workspace
from continuous_learning.data.importing.detection.track_import import (
    import_tracks,
    preview_json,
    preview_tracks,
)
from continuous_learning.projects.project_models import DETECTION
from continuous_learning.projects.projects import Projects
from continuous_learning.web.api.deps import ClassesDep, ImagesDep, LabelsDep, ProjectsDep
from continuous_learning.web.api.imports.class_choices import (
    CHOICES_MAX,
    ChoiceIn,
    SuggestionOut,
    choices_of,
)
from continuous_learning.web.api.schemas import Strict
from continuous_learning.web.api.typed_path import TypedPath

router = APIRouter(prefix="/api")


class TrackTarget(Strict):
    """Which track file to read: a MOT sequence (or its ``gt.txt``) or a CVAT for video XML."""

    path: TypedPath
    confirmed: bool = False
    type: str = DETECTION


class TrackApply(TrackTarget):
    """The file and what to do with each class name found."""

    choices: list[ChoiceIn] = Field(default_factory=list, max_length=CHOICES_MAX)
    all_listed: bool = True


class TrackVideoOut(BaseModel):
    """The video of the project the file describes."""

    id: str
    name: str
    frames: int = 0


class TrackNameOut(BaseModel):
    """A class name of the file with its boxes and the proposed mapping."""

    name: str
    boxes: int
    suggestion: SuggestionOut


class TrackPreviewOut(BaseModel):
    """The dry run: the video found and what the file holds, nothing written."""

    format: str
    video: TrackVideoOut
    tracks: int
    boxes: int
    held: int
    refused: dict[str, int]
    replaced: int
    names: list[TrackNameOut]


class TrackFramesOut(BaseModel):
    """How many frames got boxes: had none, had others, already had these."""

    set: int
    replaced: int
    same: int


class TrackImportOut(BaseModel):
    """What the import did."""

    video: TrackVideoOut
    frames: TrackFramesOut
    boxes: int
    held: int
    tracks: int
    skipped: int
    refused: dict[str, int]
    failed: int
    classes_created: list[str]


def check_track_path(body: TrackTarget, projects: Projects) -> None:
    """Refuse a path inside the data folder of the app, or a system folder the person did not confirm.

    Args:
        body: the path and ``confirmed``.
        projects: the project store (its workspace).

    Raises:
        FolderNotAbsolute: (422) if the path is not a full path.
        PathInsideWorkspace: (422) if the path is the data folder of the app or is inside it.
        FolderIsSystem: (422) if it is a system folder and ``confirmed`` is false.
        FolderIsDriveRoot: (422) if it is the root of a drive and ``confirmed`` is false.
    """
    found = absolute_path(body.path)
    ensure_outside_workspace(found, projects.workspace.root, body.path)
    ensure_confirmed(str(found), body.confirmed)


@router.post("/projects/{project_id}/labeled-import/tracks/preview")
def preview_track_file(
    project_id: str, body: TrackTarget, projects: ProjectsDep, images: ImagesDep, labels: LabelsDep
) -> TrackPreviewOut:
    """Read a MOT or CVAT for video file and tell which video it goes onto and what it holds.

    Args:
        project_id: the project id.
        body: the path (a CVAT for video XML or the folder of its export, a MOT sequence, its ``gt``
            folder, ``gt.txt`` or ``seqinfo.ini``), ``confirmed`` and ``type``.
        projects: the project store.
        images: the image store.
        labels: the label store.

    Returns:
        The video (id, name, frames), the tracks, boxes and held boxes of the file, the boxes refused by
        reason, the frames whose boxes would be replaced and each class name with its boxes and mapping.

    Raises:
        TypeNotAvailable: (422) if the annotation type does not label with boxes.
        BoxFileNotReadable: (422) if the file is not in the format.
        TrackFileIncomplete: (422) if it does not say how many frames the video has.
        TrackVideoNotFound: (422) if no video of the project has the name.
        TrackVideoFrames: (422) if none with the name has the frame count of the file.
        TrackVideoAmbiguous: (422) if several videos have both.
    """
    check_track_path(body, projects)
    preview = preview_tracks(images, labels, project_id, body.path, body.type)
    return TrackPreviewOut.model_validate(preview_json(preview))


@router.post("/projects/{project_id}/labeled-import/tracks")
def import_track_file(
    project_id: str,
    body: TrackApply,
    projects: ProjectsDep,
    images: ImagesDep,
    labels: LabelsDep,
    classes: ClassesDep,
) -> TrackImportOut:
    """Create the new classes and set the boxes of the file on the frames of its video, with their tracks.

    Args:
        project_id: the project id.
        body: the file as in the preview, ``choices`` (one per name: ``existing`` with a ``class_id``,
            ``new`` with an optional ``new_name`` or ``ignore``; a name without a choice is ignored) and
            ``all_listed`` (true by default: the file lists every object of its frames, so they are marked
            complete).
        projects: the project store.
        images: the image store.
        labels: the label store.
        classes: the classes of the workspace.

    Returns:
        The video, the frames set, replaced and unchanged, the boxes, held boxes and tracks written, the
        boxes of ignored names, the boxes refused by reason, the frames that failed and the classes created.

    Raises:
        ClassNotFound: (404) if an ``existing`` choice names a class the annotation type does not have.
        The errors of the preview.
    """
    check_track_path(body, projects)
    result = import_tracks(
        images,
        labels,
        classes,
        project_id,
        body.path,
        choices_of(body.choices),
        complete=body.all_listed,
        annotation_type=body.type,
    )
    return TrackImportOut.model_validate(result)
