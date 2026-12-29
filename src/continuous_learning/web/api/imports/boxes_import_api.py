"""Routes of the import with boxes: a preview (dry run) and the apply, from COCO, YOLO, CVAT or VOC XML.

The preview (``/labeled-import/boxes/preview``) reads the source but copies nothing; the apply
(``/labeled-import/boxes``) creates the new classes, queues an ``import_images`` job (``params.labeled``) and
answers 202, like any import. The job's result carries the labelling report. Both take the same choices as
the import with classes (``labeled_import_api``): a name maps to a class, a new class or is ignored, and the
labels are either examples, kept to measure or both (``purpose``).
"""

from collections.abc import Callable
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, status
from pydantic import BaseModel, Field

from continuous_learning.core.errors_data import BoxImportEmpty
from continuous_learning.core.job import Job
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.system_folders import ensure_confirmed, ensure_outside_workspace
from continuous_learning.data.importing.classification.labeled_plan import REPLACE
from continuous_learning.data.importing.detection.box_import import submit_import_boxes
from continuous_learning.data.importing.detection.box_plan import (
    BoxGroup,
    BoxPreview,
    build_box_preview,
    check_source,
    detect_format,
    scan_boxes,
)
from continuous_learning.data.media.image_collect import check_folder
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.classes.filters import ensure_box_type
from continuous_learning.labeling.labels import Labels
from continuous_learning.projects.classes import Classes
from continuous_learning.projects.project_models import DETECTION, require_type
from continuous_learning.projects.tasks import Tasks
from continuous_learning.web.api.deps import (
    ClassesDep,
    ImagesDep,
    LabelsDep,
    ProjectsDep,
    SchedulerDep,
    TasksDep,
)
from continuous_learning.web.api.imports.labeled_import_api import (
    CHOICES_MAX,
    ChoiceIn,
    NameSetOut,
    Purpose,
    SuggestionOut,
    choices_of,
    sets_out,
)
from continuous_learning.web.api.projects.projects_api import Strict
from continuous_learning.web.api.system.jobs_api import JobOut, job_out
from continuous_learning.web.api.typed_path import OptionalTypedPath, TypedPath

router = APIRouter(prefix="/api")


class BoxGroupOut(BaseModel):
    """A class name found with its boxes and images and the proposed mapping."""

    name: str
    label: str
    boxes: int
    images: int
    example: str
    suggestion: SuggestionOut


class BoxPreviewOut(BaseModel):
    """The dry run: what was found, nothing imported."""

    format: str
    groups: list[BoxGroupOut]
    images: int
    with_boxes: int
    without_boxes: int
    complete: int
    boxes: int
    refused: dict[str, int]
    prefix: str | None
    strip_prefix: bool
    missing: list[str]
    missing_count: int
    unlisted: int
    names: list[str]
    names_file: str | None
    clipped: int = 0
    ambiguous: list[str] = Field(default_factory=list)
    ambiguous_count: int = 0
    orphans: int = 0
    polygons: int = 0
    unreadable: list[str] = Field(default_factory=list)
    unreadable_count: int = 0
    flags: dict[str, int] = Field(default_factory=dict)
    sets: list[NameSetOut] = Field(default_factory=list)
    background: int = 0
    unlabeled: int = 0


class BoxTarget(Strict):
    """Which source to read and how: the file or folder, its format and the folder of the images."""

    path: TypedPath
    format: Literal["coco", "yolo", "cvat", "voc", "labelme"] | None = None
    images_folder: OptionalTypedPath = None
    strip_prefix: bool = False
    confirmed: bool = False
    type: str = DETECTION
    task_name: str | None = None
    job_size: int | None = None
    all_listed: bool = True
    polygons_as_boxes: bool = False


def images_folder_of(body: BoxTarget, workspace_root: Path) -> Path | None:
    """Check the folder of the images of an import, as the source is checked.

    Args:
        body: the source and its choices (``images_folder`` and ``confirmed``).
        workspace_root: the folder of the workspace.

    Returns:
        The folder, or None when the request names none.

    Raises:
        FolderNotAbsolute: (422) if it is not a full path.
        FolderNotFound: (422) if it is not a folder.
        ExportFolderInsideWorkspace: (422) if it is the data folder of the app or is inside it.
        FolderIsDriveRoot: (409) if it is the root of a drive and ``confirmed`` is False.
        FolderIsSystem: (409) if it is a system folder and ``confirmed`` is False.
    """
    if not body.images_folder:
        return None
    folder = check_folder(body.images_folder)
    ensure_outside_workspace(folder, workspace_root, body.images_folder)
    ensure_confirmed(str(folder), body.confirmed)
    return folder


class BoxApply(BoxTarget, Purpose):
    """Body of the apply: the source, the choices, the conflicts and what the labels are for."""

    choices: list[ChoiceIn] = Field(max_length=CHOICES_MAX)
    conflicts: Literal["keep", "replace"] = "keep"


def submit_annotated(
    submit: Callable[..., Job],
    found: object,
    body: BoxApply,
    params: dict[str, str | int],
    project_id: str,
    images: Images,
    labels: Labels,
    classes: Classes,
    scheduler: Scheduler,
    tasks: Tasks,
) -> JobOut:
    """Queue the import of a scan with its boxes or its polygons and masks, as the body of the apply says.

    Args:
        submit: ``submit_import_boxes`` or ``submit_import_shapes``.
        found: what the reader of the type found.
        body: the apply (``ShapeApply`` for polygons and masks).
        params: what the interface shows about the job.
        project_id: the project id.
        images: the image store.
        labels: the label store.
        classes: the classes of the workspace.
        scheduler: the job queue.
        tasks: the task store.

    Returns:
        The queued ``import_images`` job.

    Raises:
        TaskNameTaken: if another task has the name.
        JobSizeInvalid: if ``job_size`` is not a whole number from 1 to 100000.
    """
    job = submit(
        scheduler,
        images,
        labels,
        classes,
        project_id,
        found,
        choices_of(body.choices),
        body.conflicts == REPLACE,
        params,
        body.type,
        tasks.target(project_id, body.task_name, body.job_size),
        body.purpose,
        body.per_class,
        body.seed,
        body.all_listed,
    )
    return job_out(job)


def group_out(group: BoxGroup) -> BoxGroupOut:
    """Turn a group of the preview into its JSON shape.

    Args:
        group: the group.

    Returns:
        The response model.
    """
    suggestion = group.suggestion
    return BoxGroupOut(
        name=group.name,
        label=group.label,
        boxes=group.boxes,
        images=group.images,
        example=group.example,
        suggestion=SuggestionOut(
            action=suggestion.action, class_id=suggestion.class_id, name=suggestion.name
        ),
    )


def preview_out(preview: BoxPreview) -> BoxPreviewOut:
    """Turn a preview of the domain into its JSON shape.

    Args:
        preview: the preview.

    Returns:
        The response model.
    """
    return BoxPreviewOut(
        format=preview.format,
        groups=[group_out(group) for group in preview.groups],
        images=preview.images,
        with_boxes=preview.with_boxes,
        without_boxes=preview.without_boxes,
        complete=preview.complete,
        boxes=preview.boxes,
        refused=preview.refused,
        prefix=preview.prefix,
        strip_prefix=preview.strip_prefix,
        missing=preview.missing,
        missing_count=preview.missing_count,
        unlisted=preview.unlisted,
        names=preview.names,
        names_file=preview.names_file,
        clipped=preview.clipped,
        ambiguous=preview.ambiguous,
        ambiguous_count=preview.ambiguous_count,
        orphans=preview.orphans,
        polygons=preview.polygons,
        unreadable=preview.unreadable,
        unreadable_count=preview.unreadable_count,
        flags=preview.flags,
        sets=sets_out(preview.sets),
        background=preview.background,
        unlabeled=preview.unlabeled,
    )


@router.post("/projects/{project_id}/labeled-import/boxes/preview")
def preview_boxes(project_id: str, body: BoxTarget, projects: ProjectsDep) -> BoxPreviewOut:
    """Read a COCO file, a YOLO folder, a CVAT XML or Pascal VOC XML and tell what an import would do.

    Nothing is copied or hashed. The images are looked for next to the file (and under ``images`` there), or
    in ``images_folder``; the size of each is read from its header.

    Args:
        project_id: the project id (its classes of the annotation type are matched with the names found).
        body: the path, the format (none tells it from the path: ``.json`` is COCO, ``.xml`` is CVAT, a folder
            of XML files and no text file is VOC, of JSON files and no text or XML file is LabelMe, any other
            folder is YOLO; a VOC or LabelMe source is a folder or one file, and a LabelMe file must name its
            format), ``images_folder``, ``strip_prefix`` (use the suggested shared prefix for the
            suggestions),
            ``confirmed`` (after the person was warned that the path is in a system folder),
            ``all_listed`` (false: no image would be marked complete), ``polygons_as_boxes`` (read a YOLO-seg
            polygon as the smallest box that holds it, instead of refusing it) and ``type``.
        projects: the project store.

    Returns:
        Each class name found with its box and image counts and the proposed mapping, the images with and
        without boxes, how many would be marked complete (when the files list every object), the boxes the
        reader refused by reason, the images listed that were not found, and for YOLO the images with no label
        file and the names file used.

    Raises:
        ExportFolderInsideWorkspace: (422) if the folder is the data folder of the app or is inside it.
        TypeNotAvailable: (422) if the annotation type does not label with boxes.
        BoxFileNotReadable: (422) if the source is not in the format.
    """
    project = projects.get(project_id)
    root = projects.workspace.root
    source = check_source(body.path, body.format)
    ensure_outside_workspace(source, root, body.path)
    ensure_confirmed(str(source), body.confirmed)
    require_type(project, body.type)
    ensure_box_type(body.type)
    found = scan_boxes(
        source,
        detect_format(source, body.format),
        images_folder_of(body, root),
        body.polygons_as_boxes,
    )
    classes = project.classes_of(body.type)
    return preview_out(build_box_preview(found, classes, body.strip_prefix, body.all_listed))


@router.post("/projects/{project_id}/labeled-import/boxes", status_code=status.HTTP_202_ACCEPTED)
def import_boxes(
    project_id: str,
    body: BoxApply,
    images: ImagesDep,
    labels: LabelsDep,
    classes: ClassesDep,
    scheduler: SchedulerDep,
    tasks: TasksDep,
) -> JobOut:
    """Create the new classes and queue the import of the images a source lists, with their boxes.

    Args:
        project_id: the project id.
        body: the source as in the preview, ``choices`` (one per name found: ``existing`` with a
            ``class_id``, ``new`` with an optional ``new_name`` or ``ignore``; a name without a choice is
            ignored), ``conflicts`` (``keep`` or ``replace`` a different label an image already has),
            ``purpose`` (``teach_some``, the default: ``per_class`` images per class, 10 by default, teach and
            every other labelled image is kept as a hidden reference to measure; ``measure_all``;
            ``teach_all``) with ``per_class`` and ``seed``; ``all_listed`` (true by default: the files list
            every object of each image, so the images are marked complete, or No object with no box; false
            leaves them In progress); ``polygons_as_boxes`` (read a YOLO-seg polygon as the smallest box that
            holds it); ``task_name`` and ``job_size`` name and split the new task.
        images: the image store.
        labels: the label store.
        classes: the classes of the workspace.
        scheduler: the job queue.
        tasks: the task store.

    Returns:
        The queued ``import_images`` job (202); its result has the usual counts, ``task`` and ``labels``.

    Raises:
        ExportFolderInsideWorkspace: (422) if the folder is the data folder of the app or is inside it.
        TaskNameTaken: (409) if another task has the name.
        JobSizeInvalid: (422) if ``job_size`` is not a whole number from 1 to 100000.
        BoxFileNotReadable: (422) if the source is not in the format.
        BoxImportEmpty: (422) if the source gives no image (the message says what was looked for).
    """
    root = images.projects.workspace.root
    source = check_source(body.path, body.format)
    ensure_outside_workspace(source, root, body.path)
    ensure_confirmed(str(source), body.confirmed)
    annotation_format = detect_format(source, body.format)
    found = scan_boxes(
        source,
        annotation_format,
        images_folder_of(body, root),
        body.polygons_as_boxes,
    )
    if not found.images:
        raise BoxImportEmpty(annotation_format, found.orphans, len(found.missing))
    params: dict[str, str | int] = {"source": "boxes", "format": annotation_format, "path": str(source)}
    stores = (images, labels, classes, scheduler, tasks)
    return submit_annotated(submit_import_boxes, found, body, params, project_id, *stores)
