"""Routes of the import with polygons and masks: a preview (dry run) and the apply.

The sources are COCO (polygons, RLE), YOLO-seg, CVAT XML and a folder of mask PNG files. The preview
(``/labeled-import/shapes/preview``) reads the source but copies nothing; the apply
(``/labeled-import/shapes``) creates the new classes, queues an ``import_images`` job (``params.labeled``)
and answers 202. Both take the choices of the import with boxes (``boxes_import_api``); the annotation type
must be a segmentation type.
"""

from typing import Literal

from fastapi import APIRouter, status
from pydantic import BaseModel, Field

from continuous_learning.core.system_folders import ensure_confirmed, ensure_outside_workspace
from continuous_learning.data.importing.detection.box_plan import check_source
from continuous_learning.data.importing.segmentation.shape_import import submit_import_shapes
from continuous_learning.data.importing.segmentation.shape_plan import (
    ShapeGroup,
    ShapePreview,
    build_shape_preview,
    detect_shape_format,
    scan_shapes,
)
from continuous_learning.labeling.classes.filters import ensure_shape_type
from continuous_learning.projects.project_models import require_type
from continuous_learning.web.api.deps import (
    ClassesDep,
    ImagesDep,
    LabelsDep,
    ProjectsDep,
    SchedulerDep,
    TasksDep,
)
from continuous_learning.web.api.imports.boxes_import_api import (
    BoxApply,
    BoxTarget,
    images_folder_of,
    submit_annotated,
)
from continuous_learning.web.api.imports.class_choices import SuggestionOut
from continuous_learning.web.api.imports.labeled_import_api import NameSetOut, sets_out
from continuous_learning.web.api.job_schemas import JobOut

router = APIRouter(prefix="/api")


class ShapeGroupOut(BaseModel):
    """A class name found with its shapes and images, the proposed mapping and whether the source names it."""

    name: str
    label: str
    shapes: int
    images: int
    example: str
    suggestion: SuggestionOut
    known: bool


class ShapePreviewOut(BaseModel):
    """The dry run: what was found, nothing imported."""

    format: str
    groups: list[ShapeGroupOut]
    images: int
    with_shapes: int
    without_shapes: int
    complete: int
    shapes: int
    polygons: int
    masks: int
    refused: dict[str, int]
    prefix: str | None
    strip_prefix: bool
    missing: list[str]
    missing_count: int
    unlisted: int
    names: list[str]
    names_file: str | None
    ambiguous: list[str]
    ambiguous_count: int
    orphans: int
    sets: list[NameSetOut]
    unreadable: list[str] = Field(default_factory=list)
    unreadable_count: int = 0
    clipped: int = 0
    specks: int = 0
    background: int = 0
    unlabeled: int = 0


class ShapeTarget(BoxTarget):
    """Which source to read: the file or folder, its format (none tells it from the path) and the images."""

    format: Literal["coco", "yolo", "cvat", "masks", "labelme"] | None = None  # type: ignore[assignment]
    type: str


class ShapeApply(ShapeTarget, BoxApply):
    """Body of the apply: the source, the choices, the conflicts and what the labels are for."""


def shape_group_out(group: ShapeGroup) -> ShapeGroupOut:
    """Turn a group of the preview into its JSON shape.

    Args:
        group: the group.

    Returns:
        The response model.
    """
    suggestion = group.suggestion
    return ShapeGroupOut(
        name=group.name,
        label=group.label,
        shapes=group.shapes,
        images=group.images,
        example=group.example,
        suggestion=SuggestionOut(
            action=suggestion.action, class_id=suggestion.class_id, name=suggestion.name
        ),
        known=group.known,
    )


def shape_preview_out(preview: ShapePreview) -> ShapePreviewOut:
    """Turn a preview of the domain into its JSON shape.

    Args:
        preview: the preview.

    Returns:
        The response model.
    """
    fields = {
        name: getattr(preview, name)
        for name in ShapePreviewOut.model_fields
        if name not in ("groups", "sets")
    }
    groups = [shape_group_out(group) for group in preview.groups]
    return ShapePreviewOut(groups=groups, sets=sets_out(preview.sets), **fields)


@router.post("/projects/{project_id}/labeled-import/shapes/preview")
def preview_shapes(project_id: str, body: ShapeTarget, projects: ProjectsDep) -> ShapePreviewOut:
    """Read a source of polygons and masks and tell what an import would do.

    Nothing is copied or hashed. The images are looked for next to the file (and under ``images`` there), or
    in ``images_folder``.

    Args:
        project_id: the project id (its classes of the annotation type are matched with the names found).
        body: the path, the format (none tells it from the path), ``images_folder``, ``strip_prefix``,
            ``confirmed`` (after the person was warned that the path is in a system folder), ``all_listed``
            and ``type`` (a segmentation type).
        projects: the project store.

    Returns:
        Each class name found with its shape and image counts, the proposed mapping and whether the source
        names it; the images with and without shapes; the polygons and masks; the shapes refused by reason;
        the images not found.

    Raises:
        PathInsideWorkspace: (422) if the folder is the data folder of the app or is inside it.
        TypeNotAvailable: (422) if the annotation type does not label with polygons and masks.
        BoxFileNotReadable: (422) if the source is not in the format.
        BoxFormatUnknown: (422) if the format is unknown or cannot be told from the path.
        ShapeNeedsFile, ShapeNeedsFolder: (422) if the format does not fit the path (a folder or a file).
    """
    project = projects.get(project_id)
    root = projects.workspace.root
    source = check_source(body.path, body.format)
    ensure_outside_workspace(source, root, body.path)
    ensure_confirmed(str(source), body.confirmed)
    require_type(project, body.type)
    ensure_shape_type(body.type)
    annotation_format = detect_shape_format(source, body.format)
    found = scan_shapes(source, annotation_format, images_folder_of(body, root))
    classes = project.classes_of(body.type)
    preview = build_shape_preview(found, classes, body.strip_prefix, body.all_listed)
    return shape_preview_out(preview)


@router.post("/projects/{project_id}/labeled-import/shapes", status_code=status.HTTP_202_ACCEPTED)
def import_shapes(
    project_id: str,
    body: ShapeApply,
    images: ImagesDep,
    labels: LabelsDep,
    classes: ClassesDep,
    scheduler: SchedulerDep,
    tasks: TasksDep,
) -> JobOut:
    """Create the new classes and queue the import of the images of a source, with their polygons and masks.

    Args:
        project_id: the project id.
        body: the source as in the preview, ``choices`` (one per name found: ``existing``, ``new`` or
            ``ignore``), ``conflicts`` (``keep`` or ``replace`` a different label an image already has),
            ``purpose`` with ``per_class`` and ``seed``, ``all_listed``, ``task_name`` and ``job_size``.
        images: the image store.
        labels: the label store.
        classes: the classes of the workspace.
        scheduler: the job queue.
        tasks: the task store.

    Returns:
        The queued ``import_images`` job (202); its result has the usual counts, ``task`` and ``labels``.

    Raises:
        PathInsideWorkspace: (422) if the folder is the data folder of the app or is inside it.
        TaskNameTaken: (409) if another task has the name.
        JobSizeInvalid: (422) if ``job_size`` is not a whole number from 1 to 100000.
        BoxFileNotReadable: (422) if the source is not in the format.
    """
    root = images.projects.workspace.root
    source = check_source(body.path, body.format)
    ensure_outside_workspace(source, root, body.path)
    ensure_confirmed(str(source), body.confirmed)
    annotation_format = detect_shape_format(source, body.format)
    found = scan_shapes(source, annotation_format, images_folder_of(body, root))
    params: dict[str, str | int] = {"source": "shapes", "format": annotation_format, "path": str(source)}
    stores = (images, labels, classes, scheduler, tasks)
    return submit_annotated(submit_import_shapes, found, body, params, project_id, *stores)
