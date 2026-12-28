"""The diverse picks as the interface reads them: the images to label next, with their names and tasks.

The candidates are the images of the project (not excluded) that nobody labelled and that are not kept to
measure, optionally of one task; the distance is measured from the taught images of the whole project, so a
task scope still asks "what does the model not know yet". The embeddings are the stored ones: nothing is
computed by a model, and the answer works before the first learning.
"""

from continuous_learning.core.storage import JsonObject
from continuous_learning.data.groups import load_groups
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.curation.picks import farthest_first
from continuous_learning.ml.embeddings.embeddings import EmbeddingStore
from continuous_learning.projects.project_models import require_type
from continuous_learning.projects.tasks import Tasks

NOT_EMBEDDED = "not_embedded"
NOTHING_TO_PICK = "nothing_to_pick"


def build_picks(
    images: Images,
    labels: Labels,
    tasks: Tasks,
    project_id: str,
    annotation_type: str,
    count: int,
    task: int | None = None,
) -> JsonObject:
    """Pick the images to label next.

    Args:
        images: the image store.
        labels: the label store.
        tasks: the task store.
        project_id: the project.
        annotation_type: the annotation type whose labels say what is taught.
        count: how many images to pick.
        task: only the images of this task, or None for all.

    Returns:
        ``ready``, ``reason`` (``not_embedded`` when no image to pick has a vector, or ``nothing_to_pick``
        when there is no pick), ``taught`` (how many images teach) and ``picks`` (``id``, ``name``, ``task``,
        ``distance``).

    Raises:
        ProjectNotFound: if there is no such project.
        TypeNotFound: if the project does not have the annotation type.
        TaskNotFound: if ``task`` is not a task of the project.
    """
    require_type(images.projects.get(project_id), annotation_type)
    scope = None if task is None else set(tasks.get(project_id, task).images)
    groups = load_groups(images.projects.path_of(project_id))
    answer: JsonObject = {"ready": False, "reason": None, "taught": 0, "picks": []}
    if groups is None:
        answer["reason"] = NOT_EMBEDDED
        return answer
    known = images.active(project_id)
    measure = labels.reference_ids(project_id, annotation_type)
    labelled = labels.labeled_ids(project_id, annotation_type)
    store = EmbeddingStore(images.projects.workspace.root, groups.extractor_fp)
    taught_ids, taught = store.load(sorted(labelled - measure))
    waiting = [
        item
        for item in known
        if item not in labelled and item not in measure and (scope is None or item in scope)
    ]
    ids, vectors = store.load(waiting)
    answer.update(taught=len(taught_ids))
    picked = farthest_first(ids, vectors, taught, groups.by_image, count)
    member = tasks.membership(project_id)
    answer["picks"] = [
        {
            "id": pick.image_id,
            "name": known[pick.image_id].name,
            "task": member.get(pick.image_id),
            "distance": round(pick.distance, 4),
        }
        for pick in picked
    ]
    unembedded = bool(waiting) and not ids  # the embeddings cache was cleared after the groups were made
    reason = NOT_EMBEDDED if unembedded else NOTHING_TO_PICK
    answer.update(ready=bool(picked), reason=None if picked else reason)
    return answer
