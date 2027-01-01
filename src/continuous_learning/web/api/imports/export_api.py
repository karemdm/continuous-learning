"""Routes of the export: queue the export of a project to a folder, and preview and export a training set.

The export routes check the folder (new or empty, outside the workspace) and the selection, then queue an
``export_dataset`` job and answer 202; the interface polls ``/api/jobs/{id}`` and can cancel it. The preview
of a split (train, validation and test) reads the labels and writes nothing; the training set export writes
the parts to the folder chosen on this computer, and nothing is sent anywhere. The data of a version (the
images it learned from and the images it was measured on) is exported the same way.
"""

from typing import Literal

from fastapi import APIRouter, status
from pydantic import BaseModel, ConfigDict, Field

from continuous_learning.core.errors_data import ExportOptionType
from continuous_learning.core.system_folders import ensure_confirmed
from continuous_learning.data.export.dataset_export import submit_export
from continuous_learning.data.export.files import check_export_folder
from continuous_learning.data.export.plan import FOLDERS, ExportOptions
from continuous_learning.data.export.split import DEFAULT_SHARES, SHARE_TOTAL, SplitOptions
from continuous_learning.data.export.split_preview import preview_split
from continuous_learning.data.export.training_set import submit_training_export
from continuous_learning.data.formats.shapes import INSTANCE, MASK_CLASSES, SEMANTIC
from continuous_learning.data.formats.track_files import TRACK_FORMATS
from continuous_learning.labeling.classes.constants import BOX_TYPES, OBJECT_TYPES, SHAPE_TYPES
from continuous_learning.labeling.classes.reserve import default_seed
from continuous_learning.ml.versions.version_set import submit_version_export
from continuous_learning.projects.project_models import default_type
from continuous_learning.web.api.deps import (
    ImagesDep,
    LabelsDep,
    ProjectsDep,
    SchedulerDep,
    TagsDep,
    TasksDep,
    VersionNumber,
)
from continuous_learning.web.api.job_schemas import JobOut, job_out
from continuous_learning.web.api.schemas import TYPE_PATH, Strict
from continuous_learning.web.api.typed_path import TypedPath

router = APIRouter(prefix="/api")

IDS_MAX = 100_000
DEFAULT_BOX_FORMAT = "coco"
SEED_MAX = 2**32 - 1


class ExportBody(Strict):
    """Body of ``POST /api/projects/{id}/export``."""

    folder: TypedPath
    scope: Literal["all", "labeled", "selected"] = "all"
    ids: list[str] = Field(default_factory=list, max_length=IDS_MAX)
    layout: Literal["folders", "csv"] | None = None
    masks: bool = False
    reference: bool = False
    format: (
        Literal["coco", "yolo", "cvat", "voc", "labelme", "masks", "mask_classes", "mot", "cvat_video"] | None
    ) = None
    output: Literal["instance", "semantic"] | None = None
    confirmed: bool = False
    type: str | None = None
    task: int | None = Field(default=None, ge=1)
    exact_outlines: bool = False
    video: str | None = Field(default=None, min_length=1, max_length=64)


@router.post("/projects/{project_id}/export", status_code=status.HTTP_202_ACCEPTED)
def export_project(
    project_id: str,
    body: ExportBody,
    projects: ProjectsDep,
    images: ImagesDep,
    labels: LabelsDep,
    scheduler: SchedulerDep,
    tasks: TasksDep,
    tags: TagsDep,
) -> JobOut:
    """Queue the export of a project as class folders, a CSV with images, boxes or polygons and masks.

    Args:
        project_id: the project id.
        body: ``folder`` (new or empty, outside the workspace; nothing is ever overwritten), ``scope``
            (``all``, ``labeled`` or ``selected`` with the image ``ids``), ``layout`` (for classes:
            ``folders``, the default, or ``csv``), ``masks`` (also copy the segmentation masks),
            ``reference`` (also export what an import kept to measure: the boxes or shapes of a ``type`` of
            objects; for classes, the images kept to measure, which the scope ``labeled`` otherwise leaves out
            and counts as ``kept_to_measure_left_out``; in class folders they go to ``reference/<class>/``),
            ``format`` (for a ``type`` of boxes: ``coco``, ``yolo``, ``cvat``, ``voc`` or ``labelme``; for
            polygons and masks: ``coco``, ``yolo``, ``cvat``, ``labelme``, ``masks`` or ``mask_classes``;
            ``coco`` when none; ``masks`` does not apply), ``output`` (for polygons and masks: ``instance``,
            each object, with ``coco``, ``yolo``, ``cvat``, ``labelme`` or ``masks``; or ``semantic``, the
            class of each pixel, with ``masks`` or ``mask_classes``; when none, ``semantic`` for
            ``mask_classes``, the only one it writes, else ``instance``), ``confirmed``
            (True after the person was warned that the folder is a system folder or the root of a drive) and
            ``type`` (whose classes and labels are exported; ``classification`` when not given, or the first
            type of a project that has no classification), ``task`` (only the images of this task) and
            ``exact_outlines`` (for ``yolo`` and ``labelme``, trace masks along every edge of their pixels;
            by default the outline is simplified while it keeps an IoU of 0.99 with the mask); ``mot`` and
            ``cvat_video`` (for a ``type`` of boxes) write every frame of the ``video`` (its id) in its order
            with the tracks of the boxes, whatever the scope and the task.
        projects: the project store.
        images: the image store.
        labels: the label store.
        scheduler: the job queue.
        tasks: the task store.
        tags: the tag store (the CSV gets a column of the tags of each image).

    Returns:
        The queued ``export_dataset`` job (202); its result has the folder and the counts. 422
        ``nothing_to_export``, ``export_option_type`` (a ``layout`` for boxes, polygons and masks, a
        ``format`` for classes or an ``output`` but for polygons and masks), ``export_output_format``,
        ``path_inside_workspace``, ``folder_not_found`` or ``type_not_available``; 409
        ``export_folder_not_empty``; 404
        ``type_not_found`` or ``task_not_found``.
    """
    project = projects.get(project_id)
    annotation_type = body.type or default_type(project)
    objects = annotation_type in OBJECT_TYPES
    refuse_option(objects, "layout", body.layout, annotation_type)
    refuse_option(not objects, "format", body.format, annotation_type)
    refuse_option(annotation_type not in SHAPE_TYPES, "output", body.output, annotation_type)
    refuse_option(body.format not in TRACK_FORMATS, "video", body.video, annotation_type)
    ensure_confirmed(body.folder, body.confirmed)
    folder = check_export_folder(body.folder, projects.workspace.root)
    options = ExportOptions(
        body.scope,
        body.layout or FOLDERS,
        body.masks,
        tuple(body.ids),
        annotation_type,
        body.task,
        body.format or (DEFAULT_BOX_FORMAT if annotation_type in BOX_TYPES | SHAPE_TYPES else ""),
        body.output or (SEMANTIC if body.format == MASK_CLASSES else INSTANCE),
        include_reference=body.reference,
        exact_outlines=body.exact_outlines,
        video=body.video or "",
    )
    return job_out(submit_export(scheduler, images, labels, project_id, folder, options, tasks, tags))


def refuse_option(foreign: bool, option: str, value: object, annotation_type: str) -> None:
    """Refuse an option given to an export whose type does not read it, so that it is not dropped unsaid.

    Args:
        foreign: True when the type does not read the option.
        option: the name of the option in the body.
        value: its value; None when it was not given.
        annotation_type: the annotation type exported.

    Raises:
        ExportOptionType: if the option was given to a type that does not read it.
    """
    if foreign and value is not None:
        raise ExportOptionType(option, annotation_type)


class SplitPreviewBody(Strict):
    """Body of ``POST /api/projects/{id}/export/split-preview``."""

    type: str | None = None
    train: int = Field(default=DEFAULT_SHARES[0], ge=0, le=SHARE_TOTAL)
    val: int = Field(default=DEFAULT_SHARES[1], ge=0, le=SHARE_TOTAL)
    test: int = Field(default=DEFAULT_SHARES[2], ge=0, le=SHARE_TOTAL)
    seed: int | None = Field(default=None, ge=0, le=SEED_MAX)
    stratify: bool = True
    group: bool = True
    measure: bool = False


class PartOut(BaseModel):
    """One part of a split preview: its images, the images of each class id that has some, the rest."""

    images: int
    classes: dict[str, int]
    no_object: int


class SplitClassOut(BaseModel):
    """A class of the type with images in the preview."""

    id: str
    name: str


class FewOut(BaseModel):
    """A class with fewer images than ``minimum`` in a part that has a share."""

    model_config = ConfigDict(populate_by_name=True)

    class_id: str = Field(alias="class")
    part: str
    images: int


class EmptyOut(BaseModel):
    """A class with enough images in all that a part holds none of."""

    model_config = ConfigDict(populate_by_name=True)

    class_id: str = Field(alias="class")
    part: str


class SplitPreviewOut(BaseModel):
    """Answer of ``POST .../export/split-preview``: how the labelled images of a type would split."""

    seed: int
    shares: dict[str, int]
    actual: dict[str, int]
    differs: bool
    units: int
    parts: dict[str, PartOut]
    classes: list[SplitClassOut]
    few: list[FewOut]
    empty: list[EmptyOut]
    minimum: int


@router.post("/projects/{project_id}/export/split-preview")
def preview_training_split(
    project_id: str, body: SplitPreviewBody, projects: ProjectsDep, labels: LabelsDep
) -> SplitPreviewOut:
    """Preview how the labelled images of a type would split into train, validation and test.

    Args:
        project_id: the project id.
        body: ``type`` (``classification`` when not given, or the first type of a project that has none),
            the shares ``train``, ``val`` and ``test`` (percent, adding up to 100; 70, 15 and 15 by default),
            ``seed`` (none takes the seed of the project, the same as its imports), ``stratify`` (spread each
            class by the shares), ``group`` (keep near-copies and the images of one import batch in one part)
            and ``measure`` (include the images kept to measure, in test only).
        projects: the project store.
        labels: the label store.

    Returns:
        The preview (``split_preview.preview_split``): images per part and per class, and the classes with
        fewer than 3 images in a part. 422 ``split_shares``; 404 ``project_not_found`` or ``type_not_found``.
    """
    project = projects.get(project_id)
    seed = default_seed(project_id) if body.seed is None else body.seed
    options = SplitOptions((body.train, body.val, body.test), seed, body.stratify, body.group, body.measure)
    found = preview_split(labels, project_id, body.type or default_type(project), options)
    return SplitPreviewOut.model_validate(found)


class TrainingSetBody(SplitPreviewBody):
    """Body of ``POST /api/projects/{id}/export/training-set``."""

    folder: TypedPath
    confirmed: bool = False
    format: Literal["coco", "yolo", "masks"] | None = None
    output: Literal["semantic", "instance"] | None = None


@router.post("/projects/{project_id}/export/training-set", status_code=status.HTTP_202_ACCEPTED)
def export_training_set(
    project_id: str,
    body: TrainingSetBody,
    projects: ProjectsDep,
    images: ImagesDep,
    labels: LabelsDep,
    scheduler: SchedulerDep,
) -> JobOut:
    """Queue the export of a training set: the labelled images of a type split into train, val and test.

    Args:
        project_id: the project id.
        body: ``folder`` (new or empty, outside the workspace; nothing is ever overwritten), ``confirmed``
            (True after the person was warned that the folder is a system folder or the root of a drive) and
            the split, as the preview takes it: ``type``, ``train``, ``val``, ``test``, ``seed`` (the seed of
            the project when none), ``stratify``, ``group`` and ``measure``; ``format`` for a ``type`` of
            boxes: ``coco`` (the default) or ``yolo``, for polygons and masks ``masks`` (the default, with
            ``output``: ``semantic``, the class of each pixel, the default, or ``instance``, each object);
            class folders (classification, and anomaly in the layout of MVTec AD) take neither.
        projects: the project store.
        images: the image store.
        labels: the label store.
        scheduler: the job queue.

    Returns:
        The queued ``export_dataset`` job (202, ``layout`` ``training_set``); its result has the folder and
        the images of each part. 422 ``split_shares``, ``nothing_to_export``, ``training_set_format``,
        ``export_option_type`` (a ``format`` for class folders, an ``output`` but for polygons and masks),
        ``path_inside_workspace`` or ``folder_not_found``; 409 ``export_folder_not_empty``; 404
        ``project_not_found`` or ``type_not_found``.
    """
    project = projects.get(project_id)
    annotation_type = body.type or default_type(project)
    refuse_option(annotation_type not in OBJECT_TYPES, "format", body.format, annotation_type)
    refuse_option(annotation_type not in SHAPE_TYPES, "output", body.output, annotation_type)
    ensure_confirmed(body.folder, body.confirmed)
    folder = check_export_folder(body.folder, projects.workspace.root)
    seed = default_seed(project_id) if body.seed is None else body.seed
    options = SplitOptions((body.train, body.val, body.test), seed, body.stratify, body.group, body.measure)
    return job_out(
        submit_training_export(
            scheduler,
            images,
            labels,
            project_id,
            folder,
            annotation_type,
            options,
            body.format or "",
            body.output or SEMANTIC,
        )
    )


class VersionDataBody(Strict):
    """Body of ``POST /api/projects/{id}/types/{type}/models/{number}/export-data``."""

    folder: TypedPath
    confirmed: bool = False
    format: Literal["coco", "yolo", "masks"] | None = None
    output: Literal["semantic", "instance"] = "semantic"


@router.post(TYPE_PATH + "/models/{number}/export-data", status_code=status.HTTP_202_ACCEPTED)
def export_version_data(
    project_id: str,
    annotation_type: str,
    number: VersionNumber,
    body: VersionDataBody,
    projects: ProjectsDep,
    images: ImagesDep,
    labels: LabelsDep,
    scheduler: SchedulerDep,
) -> JobOut:
    """Queue the export of the data of a version: what it learned from in ``train``, its checks in ``test``.

    Args:
        project_id: the project id.
        annotation_type: the annotation type of the version.
        number: the version.
        body: ``folder`` (new or empty, outside the workspace), ``confirmed`` (True after the warning about
            a system folder or the root of a drive), and ``format`` and ``output`` as a training set has them.
        projects: the project store.
        images: the image store.
        labels: the label store.
        scheduler: the job queue.

    Returns:
        The queued ``export_dataset`` job (202, ``layout`` ``training_set`` with the ``version``); the
        ``split`` of its manifest has the version, ``teaching``, ``check``, ``check_from`` and ``missing``.
        422 ``version_data_missing``, ``nothing_to_export``, ``training_set_format``, ``type_not_available``,
        ``path_inside_workspace`` or ``folder_not_found``; 409 ``export_folder_not_empty``; 404
        ``project_not_found``, ``type_not_found`` or ``model_not_found``.
    """
    projects.get(project_id)
    ensure_confirmed(body.folder, body.confirmed)
    folder = check_export_folder(body.folder, projects.workspace.root)
    return job_out(
        submit_version_export(
            scheduler,
            images,
            labels,
            project_id,
            folder,
            annotation_type,
            number,
            body.format or "",
            body.output,
        )
    )
