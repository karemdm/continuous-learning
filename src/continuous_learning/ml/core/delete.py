"""Delete a model version: what it takes (``version_impact``) and the deletion itself (``delete_version``).

A version is a folder, ``models/m<N>``: its card, the ids of its examples, its answers and, for a fine-tuned
one, its weights. Deleting it removes that folder and the suggestions it wrote that are still waiting on the
images (every annotation type: classes, boxes, masks and regions; ``labeling/classes/drop.py``). Labels never
change, those that came from an accepted or corrected suggestion included, and neither do the suggestions of
other versions (a version whose suggestions were all replaced changes nothing on the images) nor the logs of
the trainings. The number is remembered (``models.retire_number``) so it is never given to a later learning.
The current version cannot be deleted (a person makes another one current first), and neither can a version
that a job of the queue is using.
"""

import shutil
from functools import partial
from pathlib import Path

from continuous_learning.core.errors_ml import ModelInUse, ModelIsCurrent
from continuous_learning.core.job import ACTIVE_STATES
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.storage import JsonObject
from continuous_learning.labeling.classes.drop import is_model
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.core.train_run import MEASURE, PREDICT
from continuous_learning.ml.versions.history import DELETED, drop_note, record_event
from continuous_learning.ml.versions.model_export import EXPORT
from continuous_learning.ml.versions.models import retire_number, version_card, version_dir
from continuous_learning.ml.versions.promote import APPLY
from continuous_learning.ml.versions.versions import read_answers, read_current
from continuous_learning.projects.project_models import require_type

USING_KINDS = frozenset({PREDICT, MEASURE, EXPORT, APPLY})
WEIGHTS_FOLDER = "weights"


def folder_bytes(folder: Path) -> int:
    """Add up the size of the files of a folder.

    Args:
        folder: the folder.

    Returns:
        The bytes of every file inside it, subfolders included (0 when it does not exist).
    """
    return sum(item.stat().st_size for item in folder.rglob("*") if item.is_file()) if folder.is_dir() else 0


def busy_reason(scheduler: Scheduler, project_id: str, annotation_type: str, number: int) -> str | None:
    """Tell which jobs of the queue use a version.

    Args:
        scheduler: the job queue.
        project_id: the project.
        annotation_type: the annotation type.
        number: the version.

    Returns:
        The kinds of the queued or running jobs that predict, export or apply this version (the interface puts
        them in words), joined by a comma; None when none does.
    """
    kinds = {
        job.kind
        for job in scheduler.list(project_id)
        if job.kind in USING_KINDS
        and job.state in ACTIVE_STATES
        and job.params.get("model") == number
        and job.params.get("type") == annotation_type
    }
    return ", ".join(sorted(kinds)) if kinds else None


def version_impact(
    scheduler: Scheduler, labels: Labels, project_id: str, annotation_type: str, number: int
) -> JsonObject:
    """Say what deleting a version takes, so the confirmation shows real numbers.

    Args:
        scheduler: the job queue.
        labels: the label store.
        project_id: the project.
        annotation_type: the annotation type.
        number: the version.

    Returns:
        ``number``; ``examples`` it learned from; ``answers`` it kept (one per image it saw);
        ``suggestions``: the images that hold a pending suggestion of it (they lose it); ``weights_bytes``
        and ``bytes`` (the weights and the whole folder); ``current`` (it is the current version, so it
        cannot be deleted); ``busy`` (why a job of the queue keeps it, or None).

    Raises:
        ProjectNotFound: if the project does not exist.
        TypeNotFound: if the project does not have the annotation type.
        ModelNotFound: if the type has no such version.
    """
    require_type(labels.projects.get(project_id), annotation_type)
    project_dir = labels.projects.path_of(project_id)
    card = version_card(project_dir, annotation_type, number)
    folder = version_dir(project_dir, number)
    answers = read_answers(project_dir, number)
    return {
        "number": number,
        "examples": int(card.get("support", {}).get("n", 0)),
        "answers": 0 if answers is None else len(answers),
        "suggestions": len(labels.suggested_by(project_id, annotation_type, partial(is_model, number))),
        "weights_bytes": folder_bytes(folder / WEIGHTS_FOLDER),
        "bytes": folder_bytes(folder),
        "current": read_current(project_dir, annotation_type) == number,
        "busy": busy_reason(scheduler, project_id, annotation_type, number),
    }


def delete_version(
    scheduler: Scheduler, labels: Labels, project_id: str, annotation_type: str, number: int
) -> JsonObject:
    """Delete a version: its folder and its pending suggestions go, its number is never used again.

    Args:
        scheduler: the job queue.
        labels: the label store.
        project_id: the project.
        annotation_type: the annotation type.
        number: the version.

    Returns:
        ``{"deleted": number, "bytes": freed, "suggestions": images that lost a suggestion of it}``.

    Raises:
        ProjectNotFound: if the project does not exist.
        TypeNotFound: if the project does not have the annotation type.
        ModelNotFound: if the type has no such version.
        ModelIsCurrent: if it is the current version.
        ModelInUse: if a job of the queue is using it.
        WriteFailed: if a label file stays locked by another program.
    """
    require_type(labels.projects.get(project_id), annotation_type)
    project_dir = labels.projects.path_of(project_id)
    with labels.projects.lock(project_id):
        version_card(project_dir, annotation_type, number)
        if read_current(project_dir, annotation_type) == number:
            raise ModelIsCurrent(number)
        reason = busy_reason(scheduler, project_id, annotation_type, number)
        if reason is not None:
            raise ModelInUse(number, reason)
        folder = version_dir(project_dir, number)
        freed = folder_bytes(folder)
        retire_number(project_dir, number, annotation_type)
        shutil.rmtree(folder)
        record_event(project_dir, DELETED, annotation_type, number)
        drop_note(project_dir, number)
        removed = labels.drop_suggestions(project_id, annotation_type, partial(is_model, number))
    return {"deleted": number, "bytes": freed, "suggestions": removed}
