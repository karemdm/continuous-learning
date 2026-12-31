"""Routes of the example projects: the catalogue, the download (cancellable, with consent) and the project.

``GET /api/examples`` lists what is offered with its source and licence and whether it is downloaded.
``POST /api/examples/{id}/download`` queues the download job (``example_download``; the job is cancelled with
``POST /api/jobs/{id}/cancel``) and answers 409 ``example_consent_required`` when the person did not agree.
``POST /api/examples/{id}/project`` makes a project of the example's type from the downloaded folder, then the
usual import (the job is the ``import_images`` job that every import queues): for classification one class per
folder (the labelled import), for detection one class per object name of the Pascal VOC files (the box
import). In both, the images of ``_unlabeled`` come in with no label.
"""

import shutil
from dataclasses import dataclass
from pathlib import Path

from fastapi import APIRouter, Request, status
from pydantic import BaseModel, Field

from continuous_learning.core.errors_install import ExampleNotDownloaded
from continuous_learning.core.errors_projects import NameTaken
from continuous_learning.core.job import Job
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.data.example_download import folder_of, is_ready, submit_example_download
from continuous_learning.data.examples import Example
from continuous_learning.data.formats.boxes import VOC
from continuous_learning.data.importing.classification.labeled_folder import scan_folder
from continuous_learning.data.importing.classification.labeled_import import submit_import_labeled
from continuous_learning.data.importing.classification.labeled_names import NEW, UNLABELED, UNLABELED_NAME
from continuous_learning.data.importing.classification.labeled_plan import ClassChoice
from continuous_learning.data.importing.detection.box_import import submit_import_boxes
from continuous_learning.data.importing.detection.box_plan import scan_boxes
from continuous_learning.data.importing.reference_split import DEFAULT_PER_CLASS, TEACH_ALL, TEACH_SOME
from continuous_learning.data.media.image_collect import collect
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.labels import Labels
from continuous_learning.projects.classes import Classes
from continuous_learning.projects.project_models import CLASSIFICATION, DETECTION, NAME_MAX
from continuous_learning.projects.tasks import ImportTarget
from continuous_learning.web.api.deps import (
    ClassesDep,
    ExamplesDep,
    ImagesDep,
    LabelsDep,
    ProjectsDep,
    SchedulerDep,
    TasksDep,
    workspace_root,
)
from continuous_learning.web.api.job_schemas import JobOut, job_out
from continuous_learning.web.api.projects.projects_api import ProjectOut, project_out
from continuous_learning.web.api.schemas import Strict

router = APIRouter(prefix="/api")

NAME_TRIES = 50
SAMPLE_SEED = 1  # the same sample teaches and measures the same images every time


class ExampleOut(BaseModel):
    """An example project of the catalogue: what it is, where it comes from and whether it is downloaded."""

    id: str
    type: str
    name: dict[str, str]
    description: dict[str, str]
    author: str
    source: str
    licence: str
    licence_url: str
    images: int
    classes: list[str]
    ready: bool


class ExampleListOut(BaseModel):
    """Answer of ``GET /api/examples``."""

    examples: list[ExampleOut]


class DownloadIn(Strict):
    """Body of the download: whether the person agreed."""

    consent: bool = False


class ProjectIn(Strict):
    """Body of the project: its name (none takes the name of the example)."""

    name: str | None = Field(default=None, max_length=NAME_MAX)
    language: str = "en"


class ExampleProjectOut(BaseModel):
    """The project made from an example and the import job that fills it."""

    project: ProjectOut
    job: JobOut


def example_out(root: Path, example: Example) -> ExampleOut:
    """Turn an example into its JSON shape.

    Args:
        root: the workspace.
        example: the example.

    Returns:
        The response model (no size: the interface never shows one).
    """
    return ExampleOut(
        id=example.id,
        type=example.type,
        name=example.name,
        description=example.description,
        author=example.author,
        source=example.source,
        licence=example.licence,
        licence_url=example.licence_url,
        images=example.images,
        classes=list(example.classes),
        ready=is_ready(root, example),
    )


@router.get("/examples")
def list_examples(request: Request, examples: ExamplesDep) -> ExampleListOut:
    """List the example projects.

    Args:
        request: the request.
        examples: the catalogue.

    Returns:
        Each example with its name and description per language, author, source, licence and whether its
        images are already downloaded.
    """
    root = workspace_root(request)
    return ExampleListOut(examples=[example_out(root, item) for item in examples.examples.values()])


@router.post("/examples/{example_id}/download", status_code=status.HTTP_202_ACCEPTED)
def download_example(
    example_id: str, body: DownloadIn, request: Request, examples: ExamplesDep, scheduler: SchedulerDep
) -> JobOut:
    """Queue the download of an example (nothing is downloaded without consent).

    Args:
        example_id: the example id.
        body: ``consent``, true when the person agreed after seeing the source and the licence.
        request: the request.
        examples: the catalogue.
        scheduler: the job queue.

    Returns:
        The ``example_download`` job (202); a job already running for the example is returned as it is.

    Raises:
        ExampleNotFound: (404) if there is no such example.
        ExampleConsentRequired: (409) if a download is needed and ``consent`` is false.
    """
    example = examples.get(example_id)
    url = getattr(request.app.state, "examples_url", None)
    return job_out(submit_example_download(scheduler, workspace_root(request), example, body.consent, url))


def free_name(projects: ProjectsDep, wanted: str) -> str:
    """Find a project name that is free: the wanted one, or with a number after it.

    Args:
        projects: the project store.
        wanted: the name.

    Returns:
        ``wanted``, or ``wanted 2``, ``wanted 3``... the first that no project has.
    """
    taken = {project.name.casefold() for project in projects.list_projects()}
    if wanted.casefold() not in taken:
        return wanted
    for number in range(2, NAME_TRIES):
        if f"{wanted} {number}".casefold() not in taken:
            return f"{wanted} {number}"
    raise NameTaken(wanted)


@dataclass(frozen=True)
class Stores:
    """What an example import writes to.

    Attributes:
        scheduler: the job queue.
        images: the image store.
        labels: the label store.
        classes: the classes of the workspace.
    """

    scheduler: Scheduler
    images: Images
    labels: Labels
    classes: Classes


def purpose_of(example: Example) -> tuple[str, int]:
    """Give what the labels of an example are for.

    Args:
        example: the example.

    Returns:
        ``teach_some`` with the images per class that teach, or ``teach_all`` with the default number.
    """
    if example.teach_per_class:
        return TEACH_SOME, example.teach_per_class
    return TEACH_ALL, DEFAULT_PER_CLASS


def import_classes(
    stores: Stores, project_id: str, folder: Path, example: Example, target: ImportTarget
) -> Job:
    """Queue the labelled import of a classification example: one class per folder.

    Args:
        stores: what the import writes to.
        project_id: the new project.
        folder: the unpacked folder of the classes.
        example: the example.
        target: the task that gets the images.

    Returns:
        The queued ``import_images`` job.
    """
    found = scan_folder(folder, "root", 1)
    names = dict.fromkeys(key for key in found.scan.keys if key)
    choices = [ClassChoice(name, UNLABELED if name == UNLABELED_NAME else NEW) for name in names]
    purpose, per_class = purpose_of(example)
    params: dict[str, str | int] = {"source": "example", "example": example.id}
    return submit_import_labeled(
        stores.scheduler,
        stores.images,
        stores.labels,
        stores.classes,
        project_id,
        found.scan,
        choices,
        False,
        False,
        params,
        False,
        CLASSIFICATION,
        target,
        purpose,
        per_class,
        SAMPLE_SEED,
    )


def import_boxes(
    stores: Stores, project_id: str, folder: Path, example: Example, target: ImportTarget
) -> Job:
    """Queue the box import of a detection example: one class per object name, the rest to label.

    Args:
        stores: what the import writes to.
        project_id: the new project.
        folder: the unpacked folder (images, Pascal VOC files and ``_unlabeled``).
        example: the example.
        target: the task that gets the images.

    Returns:
        The queued ``import_images`` job.
    """
    scan = scan_boxes(folder / example.annotations_folder, VOC, folder / example.images_folder)
    names = dict.fromkeys(box.name for entry in scan.images for box in entry.boxes)
    unlabeled = folder / UNLABELED_NAME
    extra = collect([unlabeled]).candidates if unlabeled.is_dir() else []
    purpose, per_class = purpose_of(example)
    return submit_import_boxes(
        stores.scheduler,
        stores.images,
        stores.labels,
        stores.classes,
        project_id,
        scan,
        [ClassChoice(name, NEW) for name in names],
        False,
        {"source": "example", "example": example.id},
        DETECTION,
        target,
        purpose,
        per_class,
        SAMPLE_SEED,
        unlabeled=extra,
    )


@router.post("/examples/{example_id}/project", status_code=status.HTTP_201_CREATED)
def create_example_project(
    example_id: str,
    body: ProjectIn,
    request: Request,
    examples: ExamplesDep,
    projects: ProjectsDep,
    images: ImagesDep,
    labels: LabelsDep,
    classes: ClassesDep,
    scheduler: SchedulerDep,
    tasks: TasksDep,
) -> ExampleProjectOut:
    """Make a project of the example's type from a downloaded example and import its images with their labels.

    Args:
        example_id: the example id.
        body: the name of the project (none takes the example's name in ``language``; a taken name gets a
            number) and the language of that name.
        request: the request.
        examples: the catalogue.
        projects: the project store.
        images: the image store.
        labels: the label store.
        classes: the classes of the workspace.
        scheduler: the job queue.
        tasks: the task store.

    Returns:
        The new project and the queued ``import_images`` job (201).

    Raises:
        ExampleNotFound: (404) if there is no such example.
        ExampleNotDownloaded: (409) if its images were not downloaded.
        AppError: whatever stops the import from being queued; the new project is removed then.
    """
    example = examples.get(example_id)
    root = workspace_root(request)
    if not is_ready(root, example):
        raise ExampleNotDownloaded(example.id)
    shown = example.name.get(body.language) or example.name["en"]
    kind = DETECTION if example.type == DETECTION else CLASSIFICATION
    project = projects.create(free_name(projects, (body.name or shown).strip()), "", types=[kind])
    start = import_boxes if kind == DETECTION else import_classes
    stores = Stores(scheduler, images, labels, classes)
    folder = folder_of(root, example)
    try:
        job = start(stores, project.id, folder, example, tasks.target(project.id, None, None))
    except Exception:  # no import was queued: the new project goes, so no empty project is left behind
        shutil.rmtree(projects.delete(project.id), ignore_errors=True)
        raise
    return ExampleProjectOut(project=project_out(project), job=job_out(job))
