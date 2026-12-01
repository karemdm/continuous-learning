"""Make a model version current: the person chooses which version writes the suggestions (never automatic).

``make_current`` records the choice (``ml/versions.py``) and, when the version kept its answers, queues the
light job ``ml_apply_model`` that writes them as the suggestions of the images nobody labelled (an image
labelled since keeps its label: ``Labels.suggest_many`` never touches one; for boxes
``Labels.suggest_boxes_many`` writes suggestions of kind ``box``). Images added after the version
was made get no answer from it; for a fine-tuned version the prediction job (``ml/finetune.py``) answers
for them.
"""

from collections.abc import Iterator
from functools import partial

from continuous_learning.core.scheduler import LIGHT, Job, JobContext, Scheduler
from continuous_learning.core.storage import JsonObject
from continuous_learning.data.images import Images
from continuous_learning.labeling.labels import BOX_TYPES, Labels
from continuous_learning.ml.finetune import version_card
from continuous_learning.ml.versions import read_answers, write_current, writes_suggestions
from continuous_learning.projects.projects import require_type

APPLY = "ml_apply_model"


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
        context.progress(done, len(answers))
        yield pair
    context.progress(len(answers), len(answers))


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
        ``{model, suggested, cancelled}``; nothing is written when another version became current meanwhile.
    """
    project_dir = images.projects.path_of(project_id)
    answers = read_answers(project_dir, number) or {}
    if not writes_suggestions(project_dir, annotation_type, number):
        return {"model": number, "suggested": 0, "cancelled": False}
    write = labels.suggest_boxes_many if annotation_type in BOX_TYPES else labels.suggest_many
    written = write(project_id, answers_of(answers, context), annotation_type=annotation_type)
    return {"model": number, "suggested": written, "cancelled": context.cancelled()}


def make_current(
    scheduler: Scheduler, images: Images, labels: Labels, project_id: str, annotation_type: str, number: int
) -> Job | None:
    """Make a version the current one of its annotation type and queue the writing of its suggestions.

    Args:
        scheduler: the job queue.
        images: the image store.
        labels: the label store.
        project_id: the project.
        annotation_type: the annotation type.
        number: the version.

    Returns:
        The queued ``ml_apply_model`` job, or None for a version that kept no answers.

    Raises:
        ProjectNotFound: if the project does not exist.
        TypeNotFound: if the project does not have the annotation type.
        ModelNotFound: if the type has no such version.
    """
    require_type(images.projects.get(project_id), annotation_type)
    project_dir = images.projects.path_of(project_id)
    version_card(project_dir, annotation_type, number)
    with images.projects.lock(project_id):
        write_current(project_dir, annotation_type, number)
    if read_answers(project_dir, number) is None:
        return None
    run = partial(run_apply, images, labels, project_id, annotation_type, number)
    return scheduler.submit(APPLY, run, project_id, {"type": annotation_type, "model": number}, lane=LIGHT)
