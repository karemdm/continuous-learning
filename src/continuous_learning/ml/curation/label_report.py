"""The label check as the interface reads it: possible mislabels of a project, with names and tasks.

It is computed from the stored embeddings and the current labels and stored with a signature of those inputs
(``label_check_store.py``), so a Curation visit reads it again while nothing changed. When the labels changed,
a type with up to ``INLINE_MAX`` labelled images is checked again at once; a larger one answers with the check
stored before, marked ``stale``, and queues the label check job (``job``), and a type never checked answers
``reason: checking``. Only the labels a person made count: the images kept to measure stay blind and are
neither checked nor used as neighbours. It covers classification and anomaly; the other types answer
``supported: false``. The suspects of a scope are counted here and come a page at a time; the suspects among
given images (``label_check_flags``, the chips of the images shown) are asked for those images only.
"""

from collections.abc import Iterable

from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.storage import JsonObject
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.curation.label_check import Suspect
from continuous_learning.ml.curation.label_check_job import INLINE_MAX, submit_label_check
from continuous_learning.ml.curation.label_check_store import check_inputs, check_path, read_check, run_check
from continuous_learning.projects.project_models import ANOMALY, CLASSIFICATION, require_type
from continuous_learning.projects.tasks import Tasks

SUPPORTED = (CLASSIFICATION, ANOMALY)
NOT_EMBEDDED = "not_embedded"
NOT_ENOUGH = "not_enough"
CHECKING = "checking"
PAGE = 100  # suspects in one answer
PAGE_MAX = 500


def no_progress(done: int, total: int) -> None:
    """Ignore the progress of a check made within a request.

    Args:
        done: the images voted so far.
        total: the images to vote.
    """


def suspect_json(item: Suspect, names: dict[str, str], name: str, task: int | None) -> JsonObject:
    """Turn a suspect into its row.

    Args:
        item: the suspect.
        names: the name of each class id.
        name: the name of the image.
        task: the task of the image.

    Returns:
        ``id``, ``name``, ``task``, ``label`` and ``suggested`` (class id and name), ``score`` (how far the
        suggested class leads), ``shares`` (the probability of the ``label`` and of the ``suggested`` class)
        and the nearest labelled ``neighbours`` (``id``, ``class``, ``similarity``).
    """
    return {
        "id": item.image_id,
        "name": name,
        "task": task,
        "label": {"id": item.label, "name": names.get(item.label, item.label)},
        "suggested": {"id": item.suggested, "name": names.get(item.suggested, item.suggested)},
        "score": round(item.score, 4),
        "shares": {  # from the rounded figures, the same before and after the check is stored
            "label": round(round(item.share, 4) - round(item.score, 4), 4),
            "suggested": round(item.share, 4),
        },
        "neighbours": [
            {"id": other, "class": names.get(label, label), "similarity": round(value, 4)}
            for other, label, value in item.neighbours
        ],
    }


def build_label_check(
    images: Images,
    labels: Labels,
    tasks: Tasks,
    scheduler: Scheduler,
    project_id: str,
    annotation_type: str,
    task: int | None = None,
    page: tuple[int, int] = (0, PAGE),
) -> JsonObject:
    """Find the possible mislabels of a project in one annotation type.

    Args:
        images: the image store.
        labels: the label store.
        tasks: the task store.
        scheduler: the job queue (a large type is checked by a job).
        project_id: the project.
        annotation_type: the annotation type.
        task: the scope: only the suspects of this task are counted and listed; None for the whole project.
        page: the offset and the number of suspects to give.

    Returns:
        ``supported``; ``ready`` (a check of enough labelled images was read); ``reason`` (``not_embedded``
        when no labelled image has a vector, ``not_enough`` or ``checking`` when not ready); ``checked``
        (images checked); ``stale`` (the labels changed since and a job checks them again); ``job`` (the id
        of that job, or None); in the scope ``count`` and the page ``suspects`` (see ``suspect_json``).

    Raises:
        ProjectNotFound: if there is no such project.
        TypeNotFound: if the project does not have the annotation type.
    """
    project = images.projects.get(project_id)
    require_type(project, annotation_type)
    answer: JsonObject = {"supported": annotation_type in SUPPORTED, "ready": False, "reason": None}
    answer.update(checked=0, stale=False, job=None, count=0, suspects=[])
    if annotation_type not in SUPPORTED:
        return answer
    inputs = check_inputs(images, labels, project_id, annotation_type)
    if inputs is None:
        answer["reason"] = NOT_EMBEDDED
        return answer
    stored = read_check(check_path(images.projects.path_of(project_id), annotation_type))
    if stored is None or stored.signature != inputs.signature:
        if len(inputs.taught) <= INLINE_MAX:
            stored = run_check(images, project_id, annotation_type, inputs, no_progress)
        else:
            job = submit_label_check(scheduler, images, labels, project_id, annotation_type)
            answer.update(stale=stored is not None, job=job.id)
    if stored is None:
        answer["reason"] = CHECKING
        return answer
    answer["checked"] = stored.check.checked
    if not stored.check.enough:
        answer["reason"] = NOT_EMBEDDED if inputs.taught and stored.check.checked == 0 else NOT_ENOUGH
        return answer
    known = images.active(project_id)
    member = tasks.membership(project_id)
    found = [
        item
        for item in stored.check.suspects
        if item.image_id in known and (task is None or member.get(item.image_id) == task)
    ]
    names = {item.id: item.name for item in project.classes_of(annotation_type)}
    offset, limit = page
    rows = [
        suspect_json(item, names, known[item.image_id].name, member.get(item.image_id))
        for item in found[offset : offset + limit]
    ]
    answer.update(ready=True, count=len(found), suspects=rows)
    return answer


def label_check_flags(
    images: Images, project_id: str, annotation_type: str, ids: Iterable[str]
) -> dict[str, JsonObject]:
    """Give the class the label check suggests for some images (the chips of the images a screen shows).

    It reads the stored check as it is (stale or not) and never checks again.

    Args:
        images: the image store.
        project_id: the project.
        annotation_type: the annotation type.
        ids: the images.

    Returns:
        Image id to the suggested class (``id`` and ``name``); an image that is not a suspect is left out.

    Raises:
        ProjectNotFound: if there is no such project.
        TypeNotFound: if the project does not have the annotation type.
    """
    project = images.projects.get(project_id)
    require_type(project, annotation_type)
    stored = read_check(check_path(images.projects.path_of(project_id), annotation_type))
    if stored is None or annotation_type not in SUPPORTED:
        return {}
    wanted = set(ids)
    names = {item.id: item.name for item in project.classes_of(annotation_type)}
    flagged: dict[str, JsonObject] = {}
    for item in stored.check.suspects:
        if item.image_id in wanted:
            flagged[item.image_id] = {"id": item.suggested, "name": names.get(item.suggested, item.suggested)}
    return flagged
