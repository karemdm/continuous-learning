"""The application factory: the workspace is opened on startup and closed (lock released) on shutdown."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from functools import partial

from fastapi import FastAPI

from continuous_learning import __version__
from continuous_learning.core.config import Settings
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.examples import Examples
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.catalog.components import Components
from continuous_learning.ml.catalog.families import Families
from continuous_learning.ml.embeddings.embeddings import drop_everywhere
from continuous_learning.ml.envs.devices import DeviceProbe, default_ml_python
from continuous_learning.ml.envs.envs import resolve_ml_python
from continuous_learning.ml.learning.auto_learn import AutoMemory
from continuous_learning.ml.segmentation.sam_helper import SamHelpers
from continuous_learning.ml.versions.model_export import MODULES as EXPORT_MODULES
from continuous_learning.projects.annotation_types import AnnotationTypes
from continuous_learning.projects.classes import Classes
from continuous_learning.projects.projects import Projects
from continuous_learning.projects.tasks import Tasks
from continuous_learning.web import errors, pages
from continuous_learning.web.api.images import images_api, images_import_api
from continuous_learning.web.api.imports import (
    boxes_import_api,
    examples_api,
    export_api,
    labeled_import_api,
    masks_import_api,
    shapes_import_api,
)
from continuous_learning.web.api.labels import labels_api, shape_labels_api, suggestions_api
from continuous_learning.web.api.models import (
    auto_learn_api,
    embeddings_api,
    learn_api,
    maps_api,
    model_compare_api,
    model_errors_api,
    models_api,
    sam_api,
    segment_measure_api,
    unknown_api,
)
from continuous_learning.web.api.projects import projects_api, tasks_api, types_api
from continuous_learning.web.api.system import cleanup_api, envs_api, jobs_api, ml_api
from continuous_learning.web.guard import LocalOnly


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Open the workspace for the life of the server and release its lock at the end.

    The state of the app then holds ``workspace``, ``projects``, ``classes``, ``images``, ``labels``,
    ``tasks``, ``types``, ``families`` (the model family catalogue), ``components`` (the shared networks),
    ``auto_memory`` (what learning again on its own remembers), ``sam_helpers`` (the warm workers of
    click-to-segment, stopped on shutdown), ``devices`` (the probe of the ML Python,
    run on first use, or at start when the server is served) and ``scheduler``. On shutdown the running
    job is asked to cancel, the queue stops, and the label index is saved before the lock is released.

    Args:
        app: the application; ``app.state.settings`` tells which workspace to open.

    Yields:
        Nothing; the server runs inside the ``with`` block.

    Raises:
        WorkspaceInUse: if another instance holds the workspace (the server does not start).
    """
    settings: Settings = app.state.settings
    workspace = Workspace.open(settings.workspace)
    try:
        projects = Projects(workspace)
        app.state.workspace = workspace
        app.state.projects = projects
        images = Images(projects)
        images.clear_uploads()  # spooled files of jobs that a stopped run left behind
        app.state.images = images
        labels = Labels(projects, images)
        images.add_removal_listener(labels.discard)
        images.add_free_listener(partial(drop_everywhere, workspace.root))
        tasks = Tasks(projects, images)
        images.add_removal_listener(tasks.discard)
        app.state.tasks = tasks
        app.state.labels = labels
        app.state.classes = Classes(projects, labels.count_class)
        app.state.types = AnnotationTypes(projects, labels)
        families = Families()
        app.state.families = families
        components = Components()
        app.state.components = components
        app.state.examples = Examples()
        modules = [*families.requires(), *components.requires(), *EXPORT_MODULES]
        python = resolve_ml_python(settings.ml_python, workspace.root, default_ml_python())
        probe = DeviceProbe(python, modules)
        app.state.devices = probe
        if app.state.warm_probe:
            probe.warm()  # the cold import of torch must not be paid by the first visit to Models
        app.state.auto_memory = AutoMemory()
        scheduler = Scheduler(workspace)
        app.state.scheduler = scheduler
        projects.add_busy_source(
            scheduler.busy_reasons
        )  # a queued or running job keeps its project from being emptied
        scheduler.start()
        app.state.sam_helpers = SamHelpers(workspace.root)
        try:
            yield
        finally:
            app.state.sam_helpers.shutdown()  # the warm workers of click-to-segment
            scheduler.shutdown()
            labels.flush()
    finally:
        workspace.close()


def create_app(settings: Settings, warm_probe: bool = False) -> FastAPI:
    """Build the application.

    Args:
        settings: the process settings (workspace, port of the guard, default language of the errors).
        warm_probe: run the probe of the ML Python as soon as the server starts (the command line does; tests
            leave it off so no subprocess starts).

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
    app.state.warm_probe = warm_probe
    app.add_middleware(LocalOnly, port=settings.port, language=settings.language)
    errors.install(app)
    app.include_router(projects_api.router)
    app.include_router(types_api.router)
    app.include_router(images_api.router)
    app.include_router(images_import_api.router)
    app.include_router(tasks_api.router)
    app.include_router(labels_api.router)
    app.include_router(shape_labels_api.router)
    app.include_router(labeled_import_api.router)
    app.include_router(boxes_import_api.router)
    app.include_router(masks_import_api.router)
    app.include_router(shapes_import_api.router)
    app.include_router(export_api.router)
    app.include_router(jobs_api.router)
    app.include_router(ml_api.router)
    app.include_router(envs_api.router)
    app.include_router(embeddings_api.router)
    app.include_router(sam_api.router)
    app.include_router(learn_api.router)
    app.include_router(suggestions_api.router)
    app.include_router(maps_api.router)
    app.include_router(auto_learn_api.router)
    # the static ``models/compare`` goes before ``models/{number}``
    app.include_router(model_compare_api.router)
    app.include_router(models_api.router)
    app.include_router(model_errors_api.router)
    app.include_router(segment_measure_api.router)
    app.include_router(unknown_api.router)
    app.include_router(examples_api.router)
    app.include_router(cleanup_api.router)
    app.include_router(cleanup_api.storage_router)
    app.include_router(pages.router)
    app.mount("/static", pages.RevalidatedStaticFiles(directory=pages.STATIC_DIR), name="static")
    return app
