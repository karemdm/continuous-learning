"""Which families belong to an annotation type, and the family a training uses when the request names none."""

from continuous_learning.core.errors_ml import FamilyNotOfType
from continuous_learning.ml.catalog.families import TEST_PREFIX, Families
from continuous_learning.ml.core.finetune_choice import DEFAULT_FAMILY
from continuous_learning.projects.project_models import DETECTION, SEGMENTATION

# The family a training of each type uses when the request names none; every other type trains a classifier.
DEFAULT_TRAINERS: dict[str, str] = {DETECTION: "det-matching-ntt", SEGMENTATION: "ins-matching-ntt"}


def default_trainer(annotation_type: str) -> str:
    """Give the family a training of a type uses when the request names none.

    Args:
        annotation_type: the annotation type.

    Returns:
        The family id: the matching detector or segmenter for boxes and shapes, else the classifier.
    """
    return DEFAULT_TRAINERS.get(annotation_type, DEFAULT_FAMILY)


def check_family_type(families: Families, family_id: str, annotation_type: str) -> None:
    """Refuse a family made for another annotation type, naming the families of the type.

    The functionality of a family is the annotation type it learns (``detection`` for boxes, ``segmentation``
    for shapes): a classifier sent to a type of boxes, or a detector to classification, is refused here rather
    than as a family that "does not train" or "does not learn from examples".

    Args:
        families: the family catalogue.
        family_id: the family asked for.
        annotation_type: the annotation type.

    Raises:
        FamilyNotFound: if the family does not exist.
        FamilyNotOfType: if it is a family of another annotation type.
    """
    family = families.get(family_id)
    if family.functionality == annotation_type:
        return
    names = [item.id for item in families.select(annotation_type) if not item.id.startswith(TEST_PREFIX)]
    raise FamilyNotOfType(family.id, annotation_type, ", ".join(names))
