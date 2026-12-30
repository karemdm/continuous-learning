"""Routes of the import with classes: a preview (dry run) and the apply, from class folders or a CSV.

The sources are class folders (``/labeled-import/folder``) and a CSV (``/labeled-import/csv``). The preview
reads the source but copies nothing; the apply creates the new classes, queues an
``import_images`` job (``params.labeled``) and answers 202, like any import. The job's result carries the
labelling report.
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, status
from pydantic import BaseModel, Field

from continuous_learning.core.system_folders import ensure_confirmed, ensure_outside_workspace
from continuous_learning.data.importing.classification.labeled_csv import CsvScan, check_csv, scan_csv
from continuous_learning.data.importing.classification.labeled_folder import (
    MAX_LEVEL,
    FolderScan,
    scan_folder,
)
from continuous_learning.data.importing.classification.labeled_import import submit_import_labeled
from continuous_learning.data.importing.classification.labeled_plan import (
    REPLACE,
    ClassChoice,
    Preview,
    PreviewGroup,
    build_preview,
)
from continuous_learning.data.importing.reference_split import DEFAULT_PER_CLASS, NameSet
from continuous_learning.data.media.image_collect import check_folder
from continuous_learning.projects.project_models import CLASSIFICATION, require_type
from continuous_learning.web.api.deps import (
    ClassesDep,
    ImagesDep,
    LabelsDep,
    ProjectsDep,
    SchedulerDep,
    TasksDep,
)
from continuous_learning.web.api.projects.projects_api import Strict
from continuous_learning.web.api.system.jobs_api import JobOut, job_out
from continuous_learning.web.api.typed_path import TypedPath

router = APIRouter(prefix="/api")

CHOICES_MAX = 20_000
PER_CLASS_MAX = 100_000


class SuggestionOut(BaseModel):
    """What the preview proposes for a name: an existing class or a new one."""

    action: str
    class_id: str | None
    name: str | None


class PreviewGroupOut(BaseModel):
    """A name found with its images and masks and the proposed mapping."""

    name: str
    label: str
    images: int
    masks: int
    example: str
    suggestion: SuggestionOut
    kept_to_measure: int


class NameSetOut(BaseModel):
    """A kind of image of a preview: the names it shows and how many images show exactly those.

    The client counts from these, with the choices of the person, how many images teach and how many are kept
    to measure, by the rule of the apply (``reference_split.plan_sets``).
    """

    names: list[str]
    images: int


def sets_out(sets: Sequence[NameSet]) -> list[NameSetOut]:
    """Turn the sets of names of a preview into their JSON shape.

    Args:
        sets: the sets.

    Returns:
        The response models.
    """
    return [NameSetOut(names=list(item.names), images=item.images) for item in sets]


class PreviewOut(BaseModel):
    """The dry run: what was found, nothing imported."""

    groups: list[PreviewGroupOut]
    unclassified: int
    total_images: int
    total_masks: int
    prefix: str | None
    strip_prefix: bool
    ignored: int
    missing: list[str]
    missing_count: int
    masks_unsure: int
    kept_to_measure: int
    none_of_these: int = 0
    sets: list[NameSetOut] = Field(default_factory=list)
    unreadable: int = 0


class LevelOut(BaseModel):
    """A way to read the class from the folders and what it would give."""

    anchor: str
    level: int
    names: int
    example: str


class ExportOut(BaseModel):
    """A folder recognised as an export of this app (the classes of an export are in its ``labels.csv``)."""

    layout: str
    root: str
    csv: str
    is_root: bool


class FolderPreviewOut(PreviewOut):
    """The preview of a folder: the level used, the levels it offers and whether it is an export."""

    anchor: str
    level: int
    levels: list[LevelOut]
    suggested: LevelOut
    export: ExportOut | None = None


class FolderTarget(Strict):
    """Which folder to read and how: the level of the class folder, masks and the prefix."""

    path: TypedPath
    anchor: Literal["root", "file"] | None = None
    level: int | None = Field(default=None, ge=1, le=MAX_LEVEL)
    detect_masks: bool = True
    strip_prefix: bool = False
    confirmed: bool = False
    type: str = CLASSIFICATION
    task_name: str | None = None
    job_size: int | None = None


class ChoiceIn(Strict):
    """What to do with a name found: map it to a class, create a class or ignore it."""

    name: str
    action: Literal["existing", "new", "ignore", "unlabeled"]
    class_id: str | None = None
    new_name: str | None = None


class Purpose(Strict):
    """What the labels of the dataset are for: teach from a few and keep the rest to measure, or not."""

    purpose: Literal["teach_some", "measure_all", "teach_all"] = "teach_some"
    per_class: int = Field(default=DEFAULT_PER_CLASS, ge=1, le=PER_CLASS_MAX)
    seed: int | None = Field(default=None, ge=0)


class FolderApply(FolderTarget, Purpose):
    """Body of the apply of a folder: the folder, the choices, the conflicts and what the labels are for."""

    choices: list[ChoiceIn] = Field(max_length=CHOICES_MAX)
    conflicts: Literal["keep", "replace"] = "keep"
    unclassified: Literal["skip", "import"] = "skip"


def group_out(group: PreviewGroup) -> PreviewGroupOut:
    """Turn a group of the preview into its JSON shape.

    Args:
        group: the group.

    Returns:
        The response model.
    """
    suggestion = group.suggestion
    return PreviewGroupOut(
        name=group.name,
        label=group.label,
        images=group.images,
        masks=group.masks,
        example=group.example,
        kept_to_measure=group.kept_to_measure,
        suggestion=SuggestionOut(
            action=suggestion.action, class_id=suggestion.class_id, name=suggestion.name
        ),
    )


def preview_out(preview: Preview) -> PreviewOut:
    """Turn a preview of the domain into its JSON shape.

    Args:
        preview: the preview.

    Returns:
        The response model.
    """
    return PreviewOut(
        groups=[group_out(group) for group in preview.groups],
        unclassified=preview.unclassified,
        total_images=preview.total_images,
        total_masks=preview.total_masks,
        prefix=preview.prefix,
        strip_prefix=preview.strip_prefix,
        ignored=preview.ignored,
        missing=preview.missing,
        missing_count=preview.missing_count,
        masks_unsure=preview.masks_unsure,
        kept_to_measure=preview.kept_to_measure,
        none_of_these=preview.none_of_these,
        sets=sets_out(preview.sets),
        unreadable=preview.unreadable,
    )


def choices_of(body: list[ChoiceIn]) -> list[ClassChoice]:
    """Turn the choices of a request into the domain's.

    Args:
        body: the choices as received.

    Returns:
        The same choices as ``ClassChoice``.
    """
    return [ClassChoice(item.name, item.action, item.class_id, item.new_name) for item in body]


def level_out(found: FolderScan) -> list[LevelOut]:
    """Turn the levels of a folder scan into their JSON shape.

    Args:
        found: the scan.

    Returns:
        The levels.
    """
    return [
        LevelOut(anchor=item.anchor, level=item.level, names=item.names, example=item.example)
        for item in found.levels
    ]


@router.post("/projects/{project_id}/labeled-import/folder/preview")
def preview_folder(project_id: str, body: FolderTarget, projects: ProjectsDep) -> FolderPreviewOut:
    """Read a folder and tell what an import with classes would do (nothing is copied).

    Args:
        project_id: the project id (its classes are matched with the names found).
        body: the folder, the level (``anchor`` and ``level``; none takes the suggested one), ``detect_masks``
            ``strip_prefix`` (use the suggested shared prefix for the suggestions) and ``confirmed`` (True
            after the person was warned that the folder is a system folder or the root of a drive).
        projects: the project store.

    Returns:
        Each name found with its image and mask counts and the proposed mapping, the levels the folder
        offers, the shared prefix as a suggestion, ``masks_unsure`` (files named like a mask that the import
        will keep as images), ``kept_to_measure`` (images the export kept to measure: they stay kept to
        measure) and ``export`` when the folder is an export of this app (or its ``images`` folder), whose
        suggested level is then the class folder.

    Raises:
        PathInsideWorkspace: (422) if the folder is the data folder of the app or is inside it.
    """
    project = projects.get(project_id)
    folder = check_folder(body.path)
    ensure_outside_workspace(folder, projects.workspace.root, body.path)
    ensure_confirmed(str(folder), body.confirmed)
    found = scan_folder(folder, body.anchor, body.level, project.multi_label and body.type == CLASSIFICATION)
    require_type(project, body.type)
    preview = build_preview(found.scan, project.classes_of(body.type), body.detect_masks, body.strip_prefix)
    suggested = found.suggested
    export = found.export
    return FolderPreviewOut(
        **preview_out(preview).model_dump(),
        anchor=found.anchor,
        level=found.level,
        levels=level_out(found),
        suggested=LevelOut(
            anchor=suggested.anchor, level=suggested.level, names=suggested.names, example=suggested.example
        ),
        export=None
        if export is None
        else ExportOut(
            layout=export.layout, root=str(export.root), csv=str(export.csv), is_root=export.is_root
        ),
    )


@router.post("/projects/{project_id}/labeled-import/folder", status_code=status.HTTP_202_ACCEPTED)
def import_folder_labeled(
    project_id: str,
    body: FolderApply,
    images: ImagesDep,
    labels: LabelsDep,
    classes: ClassesDep,
    scheduler: SchedulerDep,
    tasks: TasksDep,
) -> JobOut:
    """Create the new classes and queue the import of a folder with its classes.

    Args:
        project_id: the project id.
        body: the folder and level as in the preview, ``choices`` (one per name found: ``existing`` with a
            ``class_id``, ``new`` with an optional ``new_name`` or ``ignore`` or ``unlabeled``; a name
            without a choice is ignored), ``conflicts`` (``keep`` or ``replace`` a different class an image
            already has) and ``unclassified`` (``skip`` or ``import`` without a label the files that have no
            class name); ``purpose`` (``teach_some``, the default: ``per_class`` images of each class, 10 by
            default, teach and every other labelled image is kept as a reference label to measure;
            ``measure_all``; ``teach_all``) with ``per_class`` and ``seed`` (none takes the one of the
            project); ``task_name`` and ``job_size`` name and split the new task.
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
    """
    folder = check_folder(body.path)
    ensure_outside_workspace(folder, images.projects.workspace.root, body.path)
    ensure_confirmed(str(folder), body.confirmed)
    several = images.projects.get(project_id).multi_label and body.type == CLASSIFICATION
    found = scan_folder(folder, body.anchor, body.level, several)
    params: dict[str, str | int] = {
        "source": "folder",
        "path": str(folder),
        "anchor": found.anchor,
        "level": found.level,
    }
    job = submit_import_labeled(
        scheduler,
        images,
        labels,
        classes,
        project_id,
        found.scan,
        choices_of(body.choices),
        body.conflicts == REPLACE,
        body.detect_masks,
        params,
        body.unclassified == "import",
        body.type,
        tasks.target(project_id, body.task_name, body.job_size),
        body.purpose,
        body.per_class,
        body.seed,
    )
    return job_out(job)


class CsvPreviewOut(PreviewOut):
    """The preview of a CSV, with the columns found and the ones used."""

    delimiter: str
    columns: list[str]
    file_column: str
    class_column: str
    rows: int
    guessed: bool


class CsvTarget(Strict):
    """Which CSV to read: the columns (none takes the usual names) and the delimiter (none detects it)."""

    path: TypedPath
    file_column: str | None = None
    class_column: str | None = None
    delimiter: Literal[",", ";", "\t"] | None = None
    strip_prefix: bool = False
    type: str = CLASSIFICATION
    task_name: str | None = None
    job_size: int | None = None


class CsvApply(CsvTarget, Purpose):
    """Body of the apply of a CSV: the CSV, the choices, the conflicts and what the labels are for."""

    choices: list[ChoiceIn] = Field(max_length=CHOICES_MAX)
    conflicts: Literal["keep", "replace"] = "keep"
    unclassified: Literal["skip", "import"] = "skip"


def read_csv(body: CsvTarget, several: bool, workspace_root: Path) -> tuple[CsvScan, str]:
    """Read the CSV of a request.

    Args:
        body: the request.
        several: True when the project has several classes per image (in the classification type a class
            cell may then hold several names joined by ``;`` or ``_none``).
        workspace_root: the data folder of the app (the CSV may not be in it, nor its rows).

    Returns:
        The scan and the path of the file as resolved.

    Raises:
        PathInsideWorkspace: (422) if the CSV is in the data folder of the app.
    """
    file = check_csv(body.path)
    ensure_outside_workspace(file, workspace_root, body.path)
    several = several and body.type == CLASSIFICATION
    scan = scan_csv(file, body.file_column, body.class_column, body.delimiter, several, workspace_root)
    return scan, str(file)


@router.post("/projects/{project_id}/labeled-import/csv/preview")
def preview_csv(project_id: str, body: CsvTarget, projects: ProjectsDep) -> CsvPreviewOut:
    """Read a CSV and tell what an import with classes would do (nothing is copied).

    Args:
        project_id: the project id (its classes are matched with the names found).
        body: the CSV, the file and class columns (none takes the usual names, ``file`` and ``class_name``
            among them), the delimiter (none detects it) and ``strip_prefix``.
        projects: the project store.

    Returns:
        The names found with their image counts and the proposed mapping, the columns of the header and the
        ones used (``guessed`` is false when no usual column name was found and the first two columns were
        taken, so the person should check them), and the rows whose file does not exist or may not be read
        (``missing``: inside the data folder of the app, or on a network share other than the CSV's).
    """
    project = projects.get(project_id)
    found, _ = read_csv(body, project.multi_label, projects.workspace.root)
    require_type(project, body.type)
    preview = build_preview(found.scan, project.classes_of(body.type), False, body.strip_prefix)
    return CsvPreviewOut(
        **preview_out(preview).model_dump(),
        delimiter=found.header.delimiter,
        columns=found.header.columns,
        file_column=found.file_column,
        class_column=found.class_column,
        rows=found.rows,
        guessed=found.guessed,
    )


@router.post("/projects/{project_id}/labeled-import/csv", status_code=status.HTTP_202_ACCEPTED)
def import_csv_labeled(
    project_id: str,
    body: CsvApply,
    images: ImagesDep,
    labels: LabelsDep,
    classes: ClassesDep,
    scheduler: SchedulerDep,
    tasks: TasksDep,
) -> JobOut:
    """Create the new classes and queue the import of the files a CSV lists, with their classes.

    Args:
        project_id: the project id.
        body: the CSV and columns as in the preview, ``choices``, ``conflicts``, ``purpose``, ``per_class``,
            ``seed``, ``task_name`` and ``job_size`` as for a folder.
        images: the image store.
        labels: the label store.
        classes: the classes of the workspace.
        scheduler: the job queue.
        tasks: the task store.

    Returns:
        The queued ``import_images`` job (202); its result has the usual counts and ``labels``, whose
        ``missing`` lists the rows whose file was not found or may not be read.
    """
    found, file = read_csv(body, images.projects.get(project_id).multi_label, images.projects.workspace.root)
    params: dict[str, str | int] = {"source": "csv", "path": file}
    job = submit_import_labeled(
        scheduler,
        images,
        labels,
        classes,
        project_id,
        found.scan,
        choices_of(body.choices),
        body.conflicts == REPLACE,
        False,
        params,
        body.unclassified == "import",
        body.type,
        tasks.target(project_id, body.task_name, body.job_size),
        body.purpose,
        body.per_class,
        body.seed,
    )
    return job_out(job)
