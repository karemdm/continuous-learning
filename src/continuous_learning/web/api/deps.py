"""The stores the routes read from the application state, as FastAPI dependencies.

Each ``get_*`` function gives the object the application made at start (``web/app.py``); each ``*Dep`` is the
annotated type a route puts on a parameter. Routers import them from here and from ``schemas`` and
``job_schemas``, never from one another.
``CheckedTypeDep`` is the annotation type of the path once the project is known to have it. ``ACCEPTED`` is
the status code of every route that starts a job.
"""

from pathlib import Path
from typing import Annotated

from fastapi import Depends, Query, Request
from fastapi import Path as PathParam

from continuous_learning.core.scheduler import Scheduler
from continuous_learning.data.examples import Examples
from continuous_learning.data.media.geometry_ignores import GeometryIgnores
from continuous_learning.data.media.image_marks import ImageMarks
from continuous_learning.data.media.image_notes import ImageNotes
from continuous_learning.data.media.image_trash import ImageTrash
from continuous_learning.data.media.images import Images
from continuous_learning.data.media.tags import Tags
from continuous_learning.labeling.checks.settings import CheckSettings
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.catalog.components import Components
from continuous_learning.ml.catalog.families import Families
from continuous_learning.ml.envs.devices import DeviceProbe
from continuous_learning.ml.segmentation.sam_helper import SamHelpers
from continuous_learning.projects.annotation_types import AnnotationTypes
from continuous_learning.projects.classes import Classes
from continuous_learning.projects.project_models import require_type
from continuous_learning.projects.projects import Projects
from continuous_learning.projects.tasks import Tasks
from continuous_learning.projects.templates import Templates

OFFSET_MAX = 2**31 - 1  # the largest offset of a page: more is refused, as every list is far shorter
OffsetQuery = Annotated[int, Query(ge=0, le=OFFSET_MAX)]  # the ``offset`` query of a paged route
ACCEPTED = 202  # the status of a route that starts a job and answers before it ends


def get_labels(request: Request) -> Labels:
    """Give the labels of the open workspace.

    Args:
        request: the request.

    Returns:
        The ``Labels`` kept in the application state.
    """
    labels: Labels = request.app.state.labels
    return labels


def get_images(request: Request) -> Images:
    """Give the images of the open workspace.

    Args:
        request: the request.

    Returns:
        The ``Images`` kept in the application state.
    """
    images: Images = request.app.state.images
    return images


def get_geometry_ignores(request: Request) -> GeometryIgnores:
    """Give the ignored geometry issues of the open workspace.

    Args:
        request: the request.

    Returns:
        The ``GeometryIgnores`` kept in the application state.
    """
    ignores: GeometryIgnores = request.app.state.geometry_ignores
    return ignores


def get_check_settings(request: Request) -> CheckSettings:
    """Give the thresholds of the geometry checks of the open workspace.

    Args:
        request: the request.

    Returns:
        The ``CheckSettings`` kept in the application state.
    """
    settings: CheckSettings = request.app.state.check_settings
    return settings


def get_marks(request: Request) -> ImageMarks:
    """Give the image flags and checks of the open workspace.

    Args:
        request: the request.

    Returns:
        The ``ImageMarks`` kept in the application state.
    """
    marks: ImageMarks = request.app.state.marks
    return marks


def get_notes(request: Request) -> ImageNotes:
    """Give the annotator notes of the open workspace.

    Args:
        request: the request.

    Returns:
        The ``ImageNotes`` kept in the application state.
    """
    notes: ImageNotes = request.app.state.notes
    return notes


def get_tags(request: Request) -> Tags:
    """Give the image tags of the open workspace.

    Args:
        request: the request.

    Returns:
        The ``Tags`` kept in the application state.
    """
    tags: Tags = request.app.state.tags
    return tags


def get_projects(request: Request) -> Projects:
    """Give the projects of the open workspace.

    Args:
        request: the request.

    Returns:
        The ``Projects`` kept in the application state.
    """
    projects: Projects = request.app.state.projects
    return projects


def get_classes(request: Request) -> Classes:
    """Give the classes of the open workspace.

    Args:
        request: the request.

    Returns:
        The ``Classes`` kept in the application state.
    """
    classes: Classes = request.app.state.classes
    return classes


def get_image_trash(request: Request) -> ImageTrash:
    """Give the image trash of the open workspace.

    Args:
        request: the request.

    Returns:
        The ``ImageTrash`` kept in the application state.
    """
    trash: ImageTrash = request.app.state.image_trash
    return trash


def get_tasks(request: Request) -> Tasks:
    """Give the tasks of the open workspace.

    Args:
        request: the request.

    Returns:
        The ``Tasks`` kept in the application state.
    """
    tasks: Tasks = request.app.state.tasks
    return tasks


def workspace_root(request: Request) -> Path:
    """Give the folder of the open workspace.

    Args:
        request: the request.

    Returns:
        The workspace folder.
    """
    root: Path = request.app.state.workspace.root
    return root


def get_scheduler(request: Request) -> Scheduler:
    """Give the job queue of the open workspace.

    Args:
        request: the request.

    Returns:
        The ``Scheduler`` kept in the application state.
    """
    scheduler: Scheduler = request.app.state.scheduler
    return scheduler


def get_examples(request: Request) -> Examples:
    """Give the catalogue of example projects.

    Args:
        request: the request.

    Returns:
        The ``Examples`` kept in the application state.
    """
    examples: Examples = request.app.state.examples
    return examples


def get_devices(request: Request) -> DeviceProbe:
    """Give the device probe of the app.

    Args:
        request: the request.

    Returns:
        The ``DeviceProbe`` kept in the application state.
    """
    devices: DeviceProbe = request.app.state.devices
    return devices


def get_families(request: Request) -> Families:
    """Give the family catalogue of the app.

    Args:
        request: the request.

    Returns:
        The ``Families`` kept in the application state.
    """
    families: Families = request.app.state.families
    return families


def get_components(request: Request) -> Components:
    """Give the component catalogue of the app.

    Args:
        request: the request.

    Returns:
        The ``Components`` kept in the application state.
    """
    components: Components = request.app.state.components
    return components


def get_types(request: Request) -> AnnotationTypes:
    """Give the annotation types of the open workspace.

    Args:
        request: the request.

    Returns:
        The ``AnnotationTypes`` kept in the application state.
    """
    types: AnnotationTypes = request.app.state.types
    return types


def get_templates(request: Request) -> Templates:
    """Give the project templates of the open workspace.

    Args:
        request: the request.

    Returns:
        The ``Templates`` kept in the application state.
    """
    templates: Templates = request.app.state.templates
    return templates


def get_sam_helpers(request: Request) -> SamHelpers:
    """Give the warm workers of click-to-segment.

    Args:
        request: the request.

    Returns:
        The ``SamHelpers`` kept in the application state.
    """
    sam_helpers: SamHelpers = request.app.state.sam_helpers
    return sam_helpers


LabelsDep = Annotated[Labels, Depends(get_labels)]
ImagesDep = Annotated[Images, Depends(get_images)]
TagsDep = Annotated[Tags, Depends(get_tags)]
MarksDep = Annotated[ImageMarks, Depends(get_marks)]
NotesDep = Annotated[ImageNotes, Depends(get_notes)]
GeometryIgnoresDep = Annotated[GeometryIgnores, Depends(get_geometry_ignores)]
CheckSettingsDep = Annotated[CheckSettings, Depends(get_check_settings)]
ProjectsDep = Annotated[Projects, Depends(get_projects)]
ClassesDep = Annotated[Classes, Depends(get_classes)]
ImageTrashDep = Annotated[ImageTrash, Depends(get_image_trash)]
TasksDep = Annotated[Tasks, Depends(get_tasks)]
SchedulerDep = Annotated[Scheduler, Depends(get_scheduler)]
ExamplesDep = Annotated[Examples, Depends(get_examples)]
DevicesDep = Annotated[DeviceProbe, Depends(get_devices)]
FamiliesDep = Annotated[Families, Depends(get_families)]
ComponentsDep = Annotated[Components, Depends(get_components)]
TypesDep = Annotated[AnnotationTypes, Depends(get_types)]
TemplatesDep = Annotated[Templates, Depends(get_templates)]
SamHelpersDep = Annotated[SamHelpers, Depends(get_sam_helpers)]
VersionNumber = Annotated[int, PathParam(ge=1)]  # the number of a version in a path, from 1


def checked_type(project_id: str, annotation_type: str, projects: ProjectsDep) -> str:
    """Check that the project of the path has the annotation type of the path.

    Args:
        project_id: the project id.
        annotation_type: the annotation type id.
        projects: the project store.

    Returns:
        The annotation type id.

    Raises:
        ProjectNotFound: (404) if the project does not exist.
        TypeNotFound: (404) if the project does not have the annotation type.
    """
    require_type(projects.get(project_id), annotation_type)
    return annotation_type


CheckedTypeDep = Annotated[str, Depends(checked_type)]
