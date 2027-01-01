"""Make a model version current: the person chooses which version writes the suggestions (never automatic).

``make_current`` records the choice (``ml/versions/versions.py``) and, when the version kept its answers,
queues the light job ``ml_apply_model`` that writes them as the suggestions of the images nobody labelled (an
image labelled since keeps its label: ``Labels.suggest_many`` never touches one; for boxes
``Labels.suggest_boxes_many`` writes suggestions of kind ``box``, then the ones of the frames of each video
are linked into tracks, ``labeling/suggestion_tracks.py``). Images added after the version was made
get no answer from it: the pending suggestions of other versions are removed once its answers are written,
or when the job is cancelled (it goes on after a restart, or when resumed),
so every suggestion left comes from the current version (Label never names a version that did not make what it
shows), and the prediction job answers for those images (``ml/learning/finetune.py`` for a fine-tuned version,
``ml/learning/memory_predict.py`` for a version of examples).

A version of polygons and masks keeps no pixels in its answers (``ml/segmentation/segment.py`` writes the
masks as files of suggestions while its version is the live one), so making it current queues its prediction
job, which writes the suggestions of the images nobody labelled; a version whose family cannot predict only
becomes current.
"""

from collections.abc import Iterator
from functools import partial

from continuous_learning.core.errors import AppError
from continuous_learning.core.job import Job
from continuous_learning.core.job_entry import JobContext
from continuous_learning.core.phases import SUGGEST
from continuous_learning.core.restart import Resume
from continuous_learning.core.scheduler import LIGHT, Scheduler
from continuous_learning.core.storage import JsonObject
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.classes.constants import BOX_TYPES, SHAPE_TYPES
from continuous_learning.labeling.classes.drop import is_model
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.catalog.families import Families
from continuous_learning.ml.envs.devices import DeviceProbe
from continuous_learning.ml.segmentation.predict import submit_predict
from continuous_learning.ml.versions.history import CURRENT, record_event
from continuous_learning.ml.versions.models import version_card
from continuous_learning.ml.versions.versions import (
    read_answers,
    read_current,
    write_current,
    writes_suggestions,
)
from continuous_learning.projects.project_models import require_type

APPLY = "ml_apply_model"
RESUME_APPLY = "versions.apply"  # how ``submit_apply`` is named in the ``Resume`` of its job


def answers_of(answers: dict[str, JsonObject], context: JobContext) -> Iterator[tuple[str, JsonObject]]:
    """Hand the answers to the label store one by one, reporting the progress and stopping on a cancel.

    Args:
        answers: image id to answer.
        context: the job context.

    Yields:
        ``(image id, answer)``.
    """
    for done, pair in enumerate(answers.items()):
        if context.cancelled():
            return
        context.progress(done, len(answers), "items", SUGGEST)
        yield pair
    context.progress(len(answers), len(answers), "items", SUGGEST)


def from_another(number: int, model: object) -> bool:
    """Tell whether a suggestion comes from another version than the current one.

    Args:
        number: the current version.
        model: the ``model`` of the suggestion.

    Returns:
        True when a version other than ``number`` wrote it (a suggestion of no version, an imported one for
        instance, stays).
    """
    return isinstance(model, int) and not isinstance(model, bool) and not is_model(number, model)


def run_apply(
    images: Images, labels: Labels, project_id: str, annotation_type: str, number: int, context: JobContext
) -> JsonObject:
    """Write the answers of a version as suggestions (the function the scheduler calls).

    Args:
        images: the image store.
        labels: the label store.
        project_id: the project.
        annotation_type: the annotation type.
        number: the version.
        context: the job context.

    Returns:
        ``{model, suggested, cleared, cancelled}`` (``cleared``: the images that lost a suggestion of another
        version); nothing is written when another version became current meanwhile. A cancel still removes
        the suggestions of the other versions, so the ones left all come from the current version (the
        images not reached yet have none until the job is resumed).
    """
    project_dir = images.projects.path_of(project_id)
    answers = read_answers(project_dir, number) or {}
    if not writes_suggestions(project_dir, annotation_type, number):
        return {"model": number, "suggested": 0, "cleared": 0, "cancelled": False}
    write = labels.suggest_boxes_many if annotation_type in BOX_TYPES else labels.suggest_many
    written = write(project_id, answers_of(answers, context), annotation_type=annotation_type)
    cancelled = context.cancelled()
    if not writes_suggestions(project_dir, annotation_type, number):
        return {"model": number, "suggested": written, "cleared": 0, "cancelled": cancelled}
    cleared = labels.drop_suggestions(project_id, annotation_type, partial(from_another, number))
    if annotation_type in BOX_TYPES:
        labels.link_suggestion_tracks(project_id, annotation_type=annotation_type)
    return {"model": number, "suggested": written, "cleared": cleared, "cancelled": cancelled}


def predict_masks(
    scheduler: Scheduler,
    images: Images,
    labels: Labels,
    families: Families | None,
    devices: DeviceProbe | None,
    project_id: str,
    annotation_type: str,
    number: int,
) -> Job | None:
    """Queue the prediction that writes the suggestions of a version of polygons and masks made current.

    Args:
        scheduler: the job queue.
        images: the image store.
        labels: the label store.
        families: the family catalogue; None queues nothing.
        devices: the device probe; None queues nothing.
        project_id: the project.
        annotation_type: the annotation type of polygons and masks.
        number: the version (already current).

    Returns:
        The queued ``ml_predict`` job, or None when the version cannot predict now (its family is gone or not
        installed, or no device runs it): the person is told when asking for the prediction again.
    """
    if families is None or devices is None:
        return None
    try:
        return submit_predict(
            scheduler, images, labels, families, devices, project_id, annotation_type, number
        )
    except AppError:
        return None


def make_current(
    scheduler: Scheduler,
    images: Images,
    labels: Labels,
    project_id: str,
    annotation_type: str,
    number: int,
    families: Families | None = None,
    devices: DeviceProbe | None = None,
) -> Job | None:
    """Make a version the current one of its annotation type and queue the writing of its suggestions.

    Args:
        scheduler: the job queue.
        images: the image store.
        labels: the label store.
        project_id: the project.
        annotation_type: the annotation type.
        number: the version.
        families: the family catalogue (polygons and masks: the prediction job needs it).
        devices: the device probe (polygons and masks: the prediction job needs it).

    Making current the version that already is records no new event, and an ``ml_apply_model`` job of the same
    version still waiting or running is given back instead of a new one, even to a call made at the same time.

    Returns:
        The queued ``ml_apply_model`` job (``ml_predict`` for polygons and masks), or None for a version that
        kept no answers or cannot predict.

    Raises:
        ProjectNotFound: if the project does not exist.
        TypeNotFound: if the project does not have the annotation type.
        ModelNotFound: if the type has no such version.
    """
    require_type(images.projects.get(project_id), annotation_type)
    project_dir = images.projects.path_of(project_id)
    version_card(project_dir, annotation_type, number)
    with images.projects.lock(project_id):
        if read_current(project_dir, annotation_type) != number:  # making current again records no new event
            write_current(project_dir, annotation_type, number)
            record_event(project_dir, CURRENT, annotation_type, number)
    if annotation_type in SHAPE_TYPES:
        return predict_masks(
            scheduler, images, labels, families, devices, project_id, annotation_type, number
        )
    if read_answers(project_dir, number) is None:
        return None
    return submit_apply(scheduler, images, labels, project_id, annotation_type, number)


def submit_apply(
    scheduler: Scheduler, images: Images, labels: Labels, project_id: str, annotation_type: str, number: int
) -> Job:
    """Queue the light job that writes the answers of a version as suggestions.

    A job of the same version still waiting or running is given back instead of a new one. After a restart
    or a cancel the job is made again (``RESUME_APPLY``) and writes the answers again; it writes nothing when
    another version became current meanwhile.

    Args:
        scheduler: the job queue.
        images: the image store.
        labels: the label store.
        project_id: the project.
        annotation_type: the annotation type.
        number: the version (already current).

    Returns:
        The ``ml_apply_model`` job.
    """
    params = {"type": annotation_type, "model": number}
    run = partial(run_apply, images, labels, project_id, annotation_type, number)
    args = {"project_id": project_id, "annotation_type": annotation_type, "number": number}
    resume = Resume(RESUME_APPLY, args)
    return scheduler.submit_once(APPLY, run, project_id, params, lane=LIGHT, resume=resume)
