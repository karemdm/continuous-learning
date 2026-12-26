"""The application factory: the workspace is opened on startup and closed (lock released) on shutdown."""

import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from functools import partial

from fastapi import FastAPI

from continuous_learning import __version__
from continuous_learning.core.app_settings import AppSettings
from continuous_learning.core.config import Settings
from continuous_learning.core.errors import AppError
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.examples import Examples
from continuous_learning.data.media.image_trash import ImageTrash
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.checks.settings import CheckSettings
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.anomaly import learn as anomaly_learn
from continuous_learning.ml.catalog.components import Components
from continuous_learning.ml.catalog.extras import standalone_modules
from continuous_learning.ml.catalog.families import Families
from continuous_learning.ml.catalog.pip_orphans import sweep as sweep_pip
from continuous_learning.ml.core.auto_clear import clear_after_learning
from continuous_learning.ml.core.resume import (
    clean_interrupted,
    close_ended_run,
    drop_finished_run,
    settle_all_runs,
)
from continuous_learning.ml.detection import detect
from continuous_learning.ml.detection import measure as detect_measure
from continuous_learning.ml.detection import predict as detect_predict
from continuous_learning.ml.embeddings import embed
from continuous_learning.ml.embeddings.embeddings import drop_everywhere
from continuous_learning.ml.envs.devices import DeviceProbe, default_ml_python
from continuous_learning.ml.envs.envs import resolve_ml_python
from continuous_learning.ml.learning import finetune
from continuous_learning.ml.learning.auto_learn import AutoMemory
from continuous_learning.ml.segmentation import measuring, sam, segment
from continuous_learning.ml.segmentation import predict as segment_predict
from continuous_learning.ml.segmentation.sam_helper import SamHelpers
from continuous_learning.ml.versions.model_export import MODULES as EXPORT_MODULES
from continuous_learning.ml.versions.models import list_cards
from continuous_learning.projects.annotation_types import AnnotationTypes
from continuous_learning.projects.classes import Classes
from continuous_learning.projects.projects import Projects
from continuous_learning.projects.tasks import Tasks
from continuous_learning.projects.templates import Templates
from continuous_learning.web import errors, pages
from continuous_learning.web.api.curation import (
    curation_api,
    curation_regions_api,
    curation_search_api,
    curation_selection_api,
)
from continuous_learning.web.api.images import (
    images_api,
    images_exclusions_api,
    images_import_api,
    images_marks_api,
    images_notes_api,
    images_saved_views_api,
    images_tags_api,
    images_trash_api,
)
from continuous_learning.web.api.imports import (
    boxes_import_api,
    examples_api,
    export_api,
    labeled_import_api,
    masks_import_api,
    results_export_api,
    shapes_import_api,
)
from continuous_learning.web.api.labels import (
    geometry_issues_api,
    geometry_settings_api,
    labels_api,
    outlines_api,
    shape_labels_api,
    suggestions_api,
)
from continuous_learning.web.api.models import (
    auto_learn_api,
    embeddings_api,
    learn_api,
    maps_api,
    model_compare_api,
    model_coverage_api,
    model_errors_api,
    model_groups_api,
    model_threshold_api,
    models_api,
    sam_api,
    segment_measure_api,
    unknown_api,
    version_history_api,
)
from continuous_learning.web.api.projects import (
    archive_api,
    cards_api,
    evaluate_options_api,
    goal_api,
    projects_api,
    task_edits_api,
    tasks_api,
    templates_api,
    types_api,
)
from continuous_learning.web.api.system import (
    browse_api,
    cleanup_api,
    envs_api,
    jobs_api,
    ml_api,
    server_api,
    trash_api,
)
from continuous_learning.web.body_limit import BodyLimit
from continuous_learning.web.compress import JsonGzip
from continuous_learning.web.guard import LocalOnly
from continuous_learning.web.headers import SecurityHeaders

LOGGER = logging.getLogger(__name__)
CLOSE_SECONDS = 30.0  # the close of the server: its warm workers and job lanes all stop within it


def count_versions(projects: Projects, project_id: str, annotation_type: str) -> int:
    """Count the model versions of an annotation type of a project (a type with versions cannot change).

    Args:
        projects: the project store.
        project_id: the project id.
        annotation_type: the annotation type id.

    Returns:
        The number of versions with a readable card.
    """
    return len(list_cards(projects.path_of(project_id), annotation_type))


def add_remakes(
    scheduler: Scheduler,
    images: Images,
    labels: Labels,
    families: Families,
    components: Components,
    devices: DeviceProbe,
) -> None:
    """Tell the queue how to make again the jobs that resume after a restart (``core/restart.py``).

    Each name is the ``Resume`` the function writes when it queues a job; the function gets the same
    arguments again, with the stores of this run of the app.

    Args:
        scheduler: the job queue.
        images: the image store.
        labels: the label store.
        families: the family catalogue.
        components: the component catalogue.
        devices: the device probe.
    """
    stores = (scheduler, images, labels, families)
    remakes = {
        segment.RESUME_TRAIN: partial(segment.submit_train, *stores, devices),
        segment_predict.RESUME_PREDICT: partial(
            segment_predict.submit_predict, *stores, devices, components=components
        ),
        measuring.RESUME_MEASURE: partial(measuring.submit_measure, *stores, devices, components=components),
        detect.RESUME_TRAIN: partial(detect.submit_train, *stores, devices, components=components),
        detect_predict.RESUME_PREDICT: partial(
            detect_predict.submit_predict, *stores, devices, components=components
        ),
        detect_measure.RESUME_MEASURE: partial(
            detect_measure.submit_measure, *stores, devices, components=components
        ),
        finetune.RESUME_TRAIN: partial(finetune.submit_train, *stores, components, devices),
        finetune.RESUME_PREDICT: partial(finetune.submit_predict, *stores, components, devices),
        anomaly_learn.RESUME_LEARN: partial(anomaly_learn.submit_learn, *stores, devices, components),
        embed.RESUME_EMBED: partial(embed.submit_embed, scheduler, images, components, devices),
        sam.RESUME_ENCODE: partial(sam.submit_encode, scheduler, images, components, devices),
    }
    for name, remake in remakes.items():
        scheduler.remakes.add(name, remake)


def check_projects(projects: Projects, labels: Labels) -> None:
    """Log the projects that cannot be read and clear the suggestions of classes the others no longer have.

    A project whose labels cannot be cleared is logged and left as it is; the server still starts.

    Args:
        projects: the project store.
        labels: the label store.
    """
    listing = projects.scan()
    for damaged in listing.damaged:
        LOGGER.warning("project %s cannot be read (%s), listed as damaged", damaged.id, damaged.code)
    for project in listing.projects:
        try:
            cleared = labels.drop_unknown_classes(project)
        except AppError as error:
            LOGGER.warning("project %s: suggestions not checked (%s)", project.id, error.code)
            continue
        if cleared:
            LOGGER.info("project %s: %d images lost a suggestion of a deleted class", project.id, cleared)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Open the workspace for the life of the server and release its lock at the end.

    The state of the app then holds ``workspace``, ``projects``, ``classes``, ``images``, ``labels``,
    ``tasks``, ``types``, ``families`` (the model family catalogue), ``components`` (the shared networks),
    ``auto_memory`` (what learning again on its own remembers), ``sam_helpers`` (the warm workers of
    click-to-segment, stopped on shutdown), ``devices`` (the probe of the ML Python,
    run on first use, or at start when the server is served; its last answer is kept in ``cache``) and
    ``scheduler``. Before the queue starts, what the interrupted jobs that do not resume left is removed
    (``clean_interrupted``), a pip a killed server left running is stopped with its empty wheels
    (``sweep_pip``), the run logs are brought up to date (``settle_all_runs``) and the queue learns
    how to make again the ones that do (``add_remakes``). On shutdown the running job is asked to cancel (a
    job that can resume goes back to the queue), the queue and the warm workers stop together within
    ``CLOSE_SECONDS``, and the label index is saved before the lock is released.

    Args:
        app: the application; ``app.state.settings`` tells which workspace to open, and ``app.state.server``
            (set by ``serve``) that the lock names the port the app is served on.

    Yields:
        Nothing; the server runs inside the ``with`` block.

    Raises:
        WorkspaceInUse: if another instance holds the workspace (the server does not start).
    """
    settings: Settings = app.state.settings
    served = getattr(app.state, "server", None) is not None  # else a command runs the app inside itself
    workspace = Workspace.open(settings.workspace, settings.port if served else None)
    try:
        projects = Projects(workspace)
        app.state.workspace = workspace
        app.state.projects = projects
        app.state.templates = Templates(workspace)
        images = Images(projects)
        images.clear_uploads()  # spooled files of jobs that a stopped run left behind
        app.state.images = images
        app.state.tags = images.tags
        app.state.marks = images.marks
        app.state.notes = images.notes
        app.state.geometry_ignores = images.geometry_ignores
        app.state.check_settings = CheckSettings(projects)
        labels = Labels(projects, images)
        images.add_removal_listener(labels.discard)
        images.add_free_listener(partial(drop_everywhere, workspace.root))
        tasks = Tasks(projects, images)
        images.add_removal_listener(tasks.discard)
        app.state.tasks = tasks
        app.state.image_trash = ImageTrash(images, tasks)
        app.state.labels = labels
        app.state.classes = Classes(projects, labels.count_class, labels.drop_class)
        app.state.types = AnnotationTypes(projects, labels, partial(count_versions, projects))
        families = Families()
        app.state.families = families
        components = Components()
        app.state.components = components
        app.state.examples = Examples()
        modules = [*families.requires(), *components.requires(), *EXPORT_MODULES, *standalone_modules()]
        python = resolve_ml_python(settings.ml_python, workspace.root, default_ml_python())
        probe = DeviceProbe(python, modules, cache=workspace.root / "cache" / "device-probe.json")
        app.state.devices = probe
        if app.state.warm:
            probe.warm()  # the cold import of torch must not be paid by the first visit to Models
        app.state.auto_memory = AutoMemory()
        scheduler = Scheduler(workspace)
        app.state.scheduler = scheduler
        app_settings = AppSettings(workspace.root)
        app.state.app_settings = app_settings
        scheduler.finished.add(
            partial(clear_after_learning, app_settings, scheduler, workspace.root, images, families)
        )
        scheduler.finished.add(partial(drop_finished_run, workspace.root))  # failed jobs leave no run folder
        scheduler.finished.add(partial(close_ended_run, projects))  # a run whose job crashed is ended
        projects.add_busy_source(
            scheduler.busy_reasons
        )  # a queued or running job keeps its project from being emptied
        check_projects(projects, labels)
        for leftover in sweep_pip(workspace.root):
            LOGGER.info("removed %s, left by a pip that was killed", leftover.name)
        for removed in clean_interrupted(workspace.root, projects, scheduler.list()):
            LOGGER.info("removed %s, left by a job that does not resume", removed)
        settle_all_runs(projects, scheduler.list())  # the Runs screen only reads
        add_remakes(scheduler, images, labels, families, components, probe)
        scheduler.start()
        app.state.sam_helpers = SamHelpers(workspace.root)
        try:
            yield
        finally:
            deadline = time.monotonic() + CLOSE_SECONDS  # one deadline for the whole close
            scheduler.request_stop()  # the lanes stop while the warm workers of click-to-segment do
            app.state.sam_helpers.shutdown(deadline)
            scheduler.shutdown(deadline=deadline)
            labels.flush()
    finally:
        workspace.close()


def warm_routes(app: FastAPI) -> None:
    """Match one address against every route, so FastAPI builds what the routes need now.

    FastAPI prepares the parameters and bodies of its routes the first time a request is matched, which cost
    seconds on the first page of a slow machine; matching here moves that to the start of the app.

    Args:
        app: the application with all its routes included.
    """
    scope = {"type": "http", "method": "GET", "path": "/", "root_path": "", "headers": [], "app": app}
    for route in app.router.routes:
        route.matches(dict(scope))


def create_app(settings: Settings, warm: bool = False) -> FastAPI:
    """Build the application.

    Args:
        settings: the process settings (workspace, port of the guard, default language of the errors).
        warm: prepare now what the first visit needs: the pages, the routes and the probe of the ML Python
            (``serve`` does; a command that runs the app inside itself makes one call, and tests leave it off
            so no subprocess starts).

    Returns:
        The FastAPI application. Run it inside its lifespan (uvicorn does, or ``with TestClient(app)``).
    """
    app = FastAPI(
        title="Continuous Learning",
        version=__version__,
        lifespan=lifespan,
        docs_url=None,  # the interactive docs load scripts from a CDN: no network use by the app
        redoc_url=None,
        openapi_url="/api/openapi.json",
    )
    app.state.settings = settings
    app.state.warm = warm
    app.add_middleware(BodyLimit, language=settings.language)  # runs after the guard
    app.add_middleware(LocalOnly, port=settings.port, language=settings.language)
    app.add_middleware(SecurityHeaders)  # runs before the guard, so it also marks the guard's refusals
    app.add_middleware(JsonGzip)  # added last: it compresses what every layer above answered
    errors.install(app)
    # the static files go before the API, so none of the ~300 modules of a page is matched against every API
    # route first (that was most of the time of its answer). The versioned address goes first: ``/static``
    # would take it as a file named ``v/...``
    app.mount(
        pages.VERSIONED_PREFIX, pages.VersionedStaticFiles(directory=pages.STATIC_DIR), name="versioned"
    )
    app.mount("/static", pages.RevalidatedStaticFiles(directory=pages.STATIC_DIR), name="static")
    app.include_router(projects_api.router)
    app.include_router(types_api.router)
    app.include_router(cards_api.router)
    app.include_router(evaluate_options_api.router)
    app.include_router(goal_api.router)
    app.include_router(templates_api.router)
    app.include_router(images_api.router)
    app.include_router(images_import_api.router)
    app.include_router(images_trash_api.router)
    app.include_router(images_exclusions_api.router)
    app.include_router(images_tags_api.router)
    app.include_router(images_marks_api.router)
    app.include_router(images_notes_api.router)
    app.include_router(images_saved_views_api.router)
    app.include_router(curation_api.router)
    app.include_router(curation_selection_api.router)
    app.include_router(curation_regions_api.router)
    app.include_router(curation_search_api.router)
    app.include_router(tasks_api.router)
    app.include_router(task_edits_api.router)
    app.include_router(labels_api.router)
    app.include_router(shape_labels_api.router)
    app.include_router(outlines_api.router)
    app.include_router(geometry_issues_api.router)
    app.include_router(geometry_settings_api.router)
    app.include_router(labeled_import_api.router)
    app.include_router(boxes_import_api.router)
    app.include_router(masks_import_api.router)
    app.include_router(shapes_import_api.router)
    app.include_router(export_api.router)
    app.include_router(results_export_api.router)
    app.include_router(archive_api.router)
    app.include_router(jobs_api.router)
    app.include_router(ml_api.router)
    app.include_router(browse_api.router)
    app.include_router(envs_api.router)
    app.include_router(embeddings_api.router)
    app.include_router(sam_api.router)
    app.include_router(learn_api.router)
    app.include_router(suggestions_api.router)
    app.include_router(maps_api.router)
    app.include_router(auto_learn_api.router)
    # the static ``models/compare`` goes before ``models/{number}``
    app.include_router(model_compare_api.router)
    app.include_router(model_coverage_api.router)
    app.include_router(model_threshold_api.router)
    app.include_router(model_groups_api.router)
    app.include_router(models_api.router)
    app.include_router(version_history_api.router)
    app.include_router(model_errors_api.router)
    app.include_router(segment_measure_api.router)
    app.include_router(unknown_api.router)
    app.include_router(examples_api.router)
    app.include_router(cleanup_api.router)
    app.include_router(trash_api.router)
    app.include_router(server_api.router)
    app.include_router(pages.router)
    if warm:
        pages.warm()  # the build, the template and the texts are ready before the first page is asked for
        warm_routes(app)
    return app
