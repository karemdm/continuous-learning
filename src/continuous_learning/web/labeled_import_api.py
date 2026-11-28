"""Routes of the import with classes: a preview (dry run) and the apply, from class folders.

The preview reads the folder but copies nothing; the apply creates the new classes, queues an
``import_images`` job (``params.labeled``) and answers 202, like any import. The job's result carries the
labelling report.
"""

from typing import Literal

from fastapi import APIRouter, status
from pydantic import BaseModel, Field

from continuous_learning.images import check_folder
from continuous_learning.labeled_folder import MAX_LEVEL, FolderScan, scan_folder
from continuous_learning.labeled_import import (
    REPLACE,
    ClassChoice,
    Preview,
    PreviewGroup,
    build_preview,
    submit_import_labeled,
)
from continuous_learning.web.images_api import ImagesDep
from continuous_learning.web.jobs_api import JobOut, SchedulerDep, job_out
from continuous_learning.web.labels_api import LabelsDep
from continuous_learning.web.projects_api import ClassesDep, ProjectsDep, Strict

router = APIRouter(prefix="/api")

CHOICES_MAX = 20_000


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


class LevelOut(BaseModel):
    """A way to read the class from the folders and what it would give."""

    anchor: str
    level: int
    names: int
    example: str


class FolderPreviewOut(PreviewOut):
    """The preview of a folder, with the level used and the levels the folder offers."""

    anchor: str
    level: int
    levels: list[LevelOut]
    suggested: LevelOut


class FolderTarget(Strict):
    """Which folder to read and how: the level of the class folder, masks and the prefix."""

    path: str = Field(min_length=1)
    anchor: Literal["root", "file"] | None = None
    level: int | None = Field(default=None, ge=1, le=MAX_LEVEL)
    detect_masks: bool = True
    strip_prefix: bool = False


class ChoiceIn(Strict):
    """What to do with a name found: map it to a class, create a class or ignore it."""

    name: str
    action: Literal["existing", "new", "ignore"]
    class_id: str | None = None
    new_name: str | None = None


class FolderApply(FolderTarget):
    """Body of the apply: the folder, the choices and what to do with a different class already set."""

    choices: list[ChoiceIn] = Field(max_length=CHOICES_MAX)
    conflicts: Literal["keep", "replace"] = "keep"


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
    """Read a folder of this computer and tell what an import with classes would do (nothing is copied).

    Args:
        project_id: the project id (its classes are matched with the names found).
        body: the folder, the level (``anchor`` and ``level``; none takes the suggested one), ``detect_masks``
            and ``strip_prefix`` (use the suggested shared prefix for the suggestions).
        projects: the project store.

    Returns:
        Each name found with its image and mask counts and the proposed mapping, the levels the folder
        offers, and the shared prefix as a suggestion.
    """
    project = projects.get(project_id)
    found = scan_folder(check_folder(body.path), body.anchor, body.level)
    preview = build_preview(found.scan, project.classes, body.detect_masks, body.strip_prefix)
    suggested = found.suggested
    return FolderPreviewOut(
        **preview_out(preview).model_dump(),
        anchor=found.anchor,
        level=found.level,
        levels=level_out(found),
        suggested=LevelOut(
            anchor=suggested.anchor, level=suggested.level, names=suggested.names, example=suggested.example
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
) -> JobOut:
    """Create the new classes and queue the import of a folder with its classes.

    Args:
        project_id: the project id.
        body: the folder and level as in the preview, ``choices`` (one per name found: ``existing`` with a
            ``class_id``, ``new`` with an optional ``new_name`` or ``ignore``; a name without a choice is
            ignored) and ``conflicts`` (``keep`` or ``replace`` a different class an image already has).
        images: the image store.
        labels: the label store.
        classes: the classes of the workspace.
        scheduler: the job queue.

    Returns:
        The queued ``import_images`` job (202); its result has the usual counts and ``labels``.
    """
    folder = check_folder(body.path)
    found = scan_folder(folder, body.anchor, body.level)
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
    )
    return job_out(job)
