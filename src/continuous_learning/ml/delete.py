"""Delete a model version: what it takes (``version_impact``) and the deletion itself (``delete_version``).

A version is a folder, ``models/m<N>``: its card, the ids of its examples, its answers and, for a fine-tuned
one, its weights. Deleting it removes that folder and nothing else: labels, the suggestions already written
and the logs of the trainings stay as they are, and the number is remembered (``models.retire_number``) so it
is never given to a later learning. The current version cannot be deleted (a person makes another one current
first), and neither can a version that a job of the queue is using.
"""

import shutil
from pathlib import Path

from continuous_learning.core.errors_ml import ModelInUse, ModelIsCurrent
from continuous_learning.core.scheduler import ACTIVE_STATES, Scheduler
from continuous_learning.core.storage import JsonObject
from continuous_learning.data.media.images import Images
from continuous_learning.ml.detection.finetune import MEASURE, PREDICT, version_card
from continuous_learning.ml.versions.model_export import EXPORT
from continuous_learning.ml.versions.models import retire_number, version_dir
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
    scheduler: Scheduler, images: Images, project_id: str, annotation_type: str, number: int
) -> JsonObject:
    """Say what deleting a version takes, so the confirmation shows real numbers.

    Args:
        scheduler: the job queue.
        images: the image store.
        project_id: the project.
        annotation_type: the annotation type.
        number: the version.

    Returns:
        ``number``; ``examples`` it learned from; ``answers`` it kept (one per image it saw);
        ``weights_bytes`` and ``bytes`` (the weights and the whole folder); ``current`` (it is the current
        version, so it cannot be deleted); ``busy`` (why a job of the queue keeps it, or None).

    Raises:
        ProjectNotFound: if the project does not exist.
        TypeNotFound: if the project does not have the annotation type.
        ModelNotFound: if the type has no such version.
    """
    require_type(images.projects.get(project_id), annotation_type)
    project_dir = images.projects.path_of(project_id)
    card = version_card(project_dir, annotation_type, number)
    folder = version_dir(project_dir, number)
    answers = read_answers(project_dir, number)
    return {
        "number": number,
        "examples": int(card.get("support", {}).get("n", 0)),
        "answers": 0 if answers is None else len(answers),
        "weights_bytes": folder_bytes(folder / WEIGHTS_FOLDER),
        "bytes": folder_bytes(folder),
        "current": read_current(project_dir, annotation_type) == number,
        "busy": busy_reason(scheduler, project_id, annotation_type, number),
    }


def delete_version(
    scheduler: Scheduler, images: Images, project_id: str, annotation_type: str, number: int
) -> JsonObject:
    """Delete a version: its folder goes, its number is never used again.

    Args:
        scheduler: the job queue.
        images: the image store.
        project_id: the project.
        annotation_type: the annotation type.
        number: the version.

    Returns:
        ``{"deleted": number, "bytes": freed}``.

    Raises:
        ProjectNotFound: if the project does not exist.
        TypeNotFound: if the project does not have the annotation type.
        ModelNotFound: if the type has no such version.
        ModelIsCurrent: if it is the current version.
        ModelInUse: if a job of the queue is using it.
    """
    require_type(images.projects.get(project_id), annotation_type)
    project_dir = images.projects.path_of(project_id)
    with images.projects.lock(project_id):
        version_card(project_dir, annotation_type, number)
        if read_current(project_dir, annotation_type) == number:
            raise ModelIsCurrent(number)
        reason = busy_reason(scheduler, project_id, annotation_type, number)
        if reason is not None:
            raise ModelInUse(number, reason)
        folder = version_dir(project_dir, number)
        freed = folder_bytes(folder)
        retire_number(project_dir, number)
        shutil.rmtree(folder)
    return {"deleted": number, "bytes": freed}
