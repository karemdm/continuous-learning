"""What a project type can do now: whether it can learn and how far it is from its last model."""

from collections import Counter
from dataclasses import dataclass, field

from continuous_learning.data.media.images import Images
from continuous_learning.labeling.classes.filters import ensure_classifier_type
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.embeddings.heads import MIN_CLASSES, MIN_PER_CLASS
from continuous_learning.ml.versions.models import list_cards
from continuous_learning.projects.project_models import CLASSIFICATION, require_type

IMAGES_UNIT = "images"  # an example of classification is an image
BOXES_UNIT = "boxes"  # an example of detection is a box
OBJECTS_UNIT = "objects"  # an example of segmentation is a polygon or a mask


@dataclass(frozen=True)
class LearnState:
    """What a project type can do now: whether it can learn and how far it is from its last model.

    Attributes:
        support: examples (labels a person made, corrected or confirmed).
        per_class: examples per class (every class of the type is listed).
        class_names: the name of each class of ``per_class``, by id.
        min_per_class: the examples a class needs to be ready for ``can_learn``.
        classes_ready: classes with at least ``MIN_PER_CLASS`` examples.
        can_learn: True when at least ``MIN_CLASSES`` classes are ready.
        latest: the number of the newest model, or None.
        new_since_last: examples more than the newest model learned from (0 without a model).
        unit: what one example of ``per_class`` is: ``images`` (classification), ``boxes`` (detection) or
            ``objects`` (segmentation).
        min_classes: the least classes that must be ready to learn.
        reason: what is missing, as a code the screens put in words (the anomaly type: ``need_normal``
            before it can learn, ``need_normal_for_suggestions`` before it can suggest), or None.
        needed: how many more images ``reason`` asks for (None without a reason).
        detection_ready: True when the project has a current detection version (a segmentation family that
            derives its masks from the boxes needs one).
    """

    support: int
    per_class: dict[str, int]
    classes_ready: int
    can_learn: bool
    latest: int | None
    new_since_last: int
    unit: str = IMAGES_UNIT
    min_classes: int = MIN_CLASSES
    reason: str | None = None
    needed: int | None = None
    detection_ready: bool = False
    class_names: dict[str, str] = field(default_factory=dict)
    min_per_class: int = MIN_PER_CLASS


def learn_state(images: Images, labels: Labels, project_id: str, annotation_type: str) -> LearnState:
    """Say whether a project type can learn and how many examples came after its last model.

    Args:
        images: the image store (it knows the project folder).
        labels: the label store.
        project_id: the project.
        annotation_type: the annotation type.

    Returns:
        The state.

    Raises:
        ProjectNotFound: if the project does not exist.
        TypeNotFound: if the project does not have the annotation type.
        TypeNotAvailable: if the label of the annotation type is not the class of the whole image.
    """
    project = images.projects.get(project_id)
    require_type(project, annotation_type)
    ensure_classifier_type(annotation_type)
    if project.multi_label and annotation_type == CLASSIFICATION:  # an image counts for each class of its set
        sets = labels.support_sets(project_id, annotation_type=annotation_type)
        support = len(sets)
        counts = Counter(class_id for classes in sets.values() for class_id in classes)
    else:
        single = labels.support(project_id, annotation_type=annotation_type)
        support = len(single)
        counts = Counter(single.values())
    per_class = {item.id: counts.get(item.id, 0) for item in project.classes_of(annotation_type)}
    ready = sum(1 for count in per_class.values() if count >= MIN_PER_CLASS)
    cards = list_cards(images.projects.path_of(project_id), annotation_type)
    last = cards[-1] if cards else None
    learned = 0 if last is None else int(last["support"]["n"])
    return LearnState(
        support=support,
        per_class=per_class,
        classes_ready=ready,
        can_learn=ready >= MIN_CLASSES,
        latest=None if last is None else int(last["number"]),
        new_since_last=0 if last is None else max(0, support - learned),
        class_names={item.id: item.name for item in project.classes_of(annotation_type)},
    )
