"""The label check as the interface reads it: possible mislabels of a project, with names and tasks.

It is computed on request, from the stored embeddings and the current labels: the check is a few matrix
products over the labelled images only (a few dozen to a few thousand), and a label changes the answer, so a
file written by the embed job would be out of date at once. Only the labels a person made count: the images
kept to measure stay blind and are neither checked nor used as neighbours. It covers classification and
anomaly; the other types answer ``supported: false``.
"""

from continuous_learning.core.storage import JsonObject
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.core.groups import load_groups
from continuous_learning.ml.curation.label_check import check_labels
from continuous_learning.ml.embeddings.embeddings import EmbeddingStore
from continuous_learning.projects.project_models import ANOMALY, CLASSIFICATION, require_type
from continuous_learning.projects.tasks import Tasks

SUPPORTED = (CLASSIFICATION, ANOMALY)
NOT_EMBEDDED = "not_embedded"
NOT_ENOUGH = "not_enough"


def build_label_check(
    images: Images, labels: Labels, tasks: Tasks, project_id: str, annotation_type: str
) -> JsonObject:
    """Find the possible mislabels of a project in one annotation type.

    Args:
        images: the image store.
        labels: the label store.
        tasks: the task store.
        project_id: the project.
        annotation_type: the annotation type.

    Returns:
        ``supported``; ``ready`` (embedded and enough labelled images); ``reason`` (``not_embedded`` or
        ``not_enough`` when not ready); ``checked`` (images checked); ``count`` and ``suspects``. A suspect
        has the image ``id``, ``name``, ``task``, its ``label`` and the class it ``suggested`` (class id and
        name), a ``score`` and its nearest labelled ``neighbours`` (``id``, ``class``, ``similarity``).

    Raises:
        ProjectNotFound: if there is no such project.
        TypeNotFound: if the project does not have the annotation type.
    """
    project = images.projects.get(project_id)
    require_type(project, annotation_type)
    answer: JsonObject = {"supported": annotation_type in SUPPORTED, "ready": False, "reason": None}
    answer.update(checked=0, count=0, suspects=[])
    if annotation_type not in SUPPORTED:
        return answer
    groups = load_groups(images.projects.path_of(project_id))
    reference = labels.reference_ids(project_id, annotation_type)
    known = images.active(project_id)
    _, page = labels.list_images(
        project_id, "labeled", 0, max(1, len(known)), annotation_type=annotation_type
    )
    taught = {
        item.id: entry.class_id
        for item, entry in page
        if entry and entry.class_id and item.id not in reference
    }
    if groups is None:
        answer["reason"] = NOT_EMBEDDED
        return answer
    store = EmbeddingStore(images.projects.workspace.root, groups.extractor_fp)
    ids, vectors = store.load(list(taught))
    result = check_labels(
        ids, vectors, [taught[item] for item in ids], [groups.by_image.get(item, item) for item in ids]
    )
    answer["checked"] = result.checked
    if not result.enough:
        answer["reason"] = NOT_ENOUGH
        return answer
    names = {item.id: item.name for item in project.classes_of(annotation_type)}
    member = tasks.membership(project_id)
    suspects: list[JsonObject] = [
        {
            "id": item.image_id,
            "name": known[item.image_id].name,
            "task": member.get(item.image_id),
            "label": {"id": item.label, "name": names.get(item.label, item.label)},
            "suggested": {"id": item.suggested, "name": names.get(item.suggested, item.suggested)},
            "score": round(item.score, 4),
            "neighbours": [
                {"id": other, "class": names.get(name, name), "similarity": round(value, 4)}
                for other, name, value in item.neighbours
            ],
        }
        for item in result.suspects
    ]
    answer.update(ready=True, count=len(suspects), suspects=suspects)
    return answer
