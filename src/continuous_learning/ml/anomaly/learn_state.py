"""Whether the anomaly type can learn and suggest: its Normal class and the Normal images a family needs.

The bank needs ``MIN_NORMAL_TO_LEARN`` (1) Normal image, or what the family names in its manifest; a
threshold needs ``MIN_NORMAL`` (5), below which nothing is suggested. ``learn_state`` says so with the
reasons ``need_normal`` and ``need_normal_for_suggestions``.
"""

from collections import Counter

from continuous_learning.data.media.images import Images
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.anomaly.anomaly import MIN_NORMAL
from continuous_learning.ml.catalog.families import Family
from continuous_learning.ml.learning.state import IMAGES_UNIT, LearnState
from continuous_learning.ml.versions.models import list_cards
from continuous_learning.projects.project_models import ANOMALY, Project, require_type

MIN_NORMAL_TO_LEARN = 1  # Normal images the bank needs

NEED_NORMAL = "need_normal"  # reasons of ``learn_state``
NEED_NORMAL_FOR_SUGGESTIONS = "need_normal_for_suggestions"


def normal_class(project: Project, annotation_type: str = ANOMALY) -> str:
    """Give the id of the reserved Normal class of the anomaly type.

    Args:
        project: the project.
        annotation_type: the annotation type.

    Returns:
        The class id.

    Raises:
        StopIteration: never for a type made by the app (it always has Normal).
    """
    return next(item.id for item in project.classes_of(annotation_type) if item.reserved)


def minimum_normal(family: Family) -> int:
    """Give the Normal images a family needs to learn.

    Args:
        family: the family.

    Returns:
        ``needs.min_per_class`` of the manifest (0 for a family that works from its prompts alone, such as
        ``ano-winclip``), ``MIN_NORMAL_TO_LEARN`` when it names none.
    """
    return max(0, int(family.needs.get("min_per_class", MIN_NORMAL_TO_LEARN)))


def learn_state(
    images: Images,
    labels: Labels,
    project_id: str,
    annotation_type: str = ANOMALY,
    minimum: int = MIN_NORMAL_TO_LEARN,
) -> LearnState:
    """Say whether the anomaly type can learn, can suggest, and how far it is from its last version.

    Args:
        images: the image store (it knows the project folder).
        labels: the label store.
        project_id: the project.
        annotation_type: the annotation type.
        minimum: the Normal images the chosen family needs (``minimum_normal``).

    Returns:
        The state: ``can_learn`` from ``minimum`` Normal images; ``reason`` ``need_normal`` before
        it (``needed`` Normal images more), ``need_normal_for_suggestions`` while there are fewer than
        ``MIN_NORMAL`` (no threshold, so no suggestion), else None. ``per_class`` counts images.

    Raises:
        ProjectNotFound: if the project does not exist.
        TypeNotFound: if the project does not have the annotation type.
    """
    project = images.projects.get(project_id)
    require_type(project, annotation_type)
    support = labels.support(project_id, annotation_type=annotation_type)
    counts = Counter(support.values())
    per_class = {item.id: counts.get(item.id, 0) for item in project.classes_of(annotation_type)}
    normal = per_class.get(normal_class(project, annotation_type), 0)
    cards = list_cards(images.projects.path_of(project_id), annotation_type)
    last = cards[-1] if cards else None
    learned = 0 if last is None else int(last["support"]["n"])
    reason, needed = None, None
    if normal < minimum:
        reason, needed = NEED_NORMAL, minimum - normal
    elif normal < MIN_NORMAL and minimum > 0:
        reason, needed = NEED_NORMAL_FOR_SUGGESTIONS, MIN_NORMAL - normal
    return LearnState(
        support=len(support),
        per_class=per_class,
        classes_ready=sum(1 for count in per_class.values() if count > 0),
        can_learn=normal >= minimum,
        latest=None if last is None else int(last["number"]),
        new_since_last=0 if last is None else max(0, len(support) - learned),
        unit=IMAGES_UNIT,
        min_classes=minimum,
        reason=reason,
        needed=needed,
        class_names={item.id: item.name for item in project.classes_of(annotation_type)},
    )
