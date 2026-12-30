"""Which families belong to an annotation type, and the family a training uses when the request names none."""

from collections.abc import Callable

from continuous_learning.core.errors_ml import FamilyNotOfType
from continuous_learning.ml.catalog.families import (
    GROUPS,
    INSTALLED,
    OTHER_GROUP,
    Families,
    Family,
    availability,
)
from continuous_learning.ml.catalog.prefixes import TEST_PREFIX
from continuous_learning.ml.core.finetune_choice import DEFAULT_FAMILY
from continuous_learning.ml.envs.devices import Probe, best_device, device_kind
from continuous_learning.projects.type_specs import TYPE_SPECS


def default_trainer(annotation_type: str) -> str:
    """Give the family a training of a type uses when the request names none.

    Args:
        annotation_type: the annotation type.

    Returns:
        The family id: the matching detector or segmenter for boxes and shapes, else the classifier.
    """
    spec = TYPE_SPECS.get(annotation_type)
    return (spec.trainer if spec else "") or DEFAULT_FAMILY


def _can_train_now(family: Family, probe: Probe) -> bool:
    """Tell whether a family can start a training now: extras installed, a device runs it, licence open.

    Args:
        family: the family.
        probe: the device probe answer.

    Returns:
        False for a family that needs an extra, runs on no detected device, is behind a licence gate or has a
        licence not verified.
    """
    return availability(family, probe).status == INSTALLED and family.licence.get("verified") is not False


def _pick_order(family: Family, kind: str) -> tuple[bool, bool, int, bool]:
    """Sort key of the families that can train: the recommended one, then by group, examples first.

    Args:
        family: the family.
        kind: the device kind of the job.

    Returns:
        The key: not recommended on the kind, the group is Domain, the place of the group, fine-tuning.
    """
    group = GROUPS.index(family.group) if family.group in GROUPS else GROUPS.index(OTHER_GROUP)
    return kind not in family.recommended_for, family.group == "domain", group, family.approach == "finetune"


def default_family(
    families: Families,
    probe: Probe,
    annotation_type: str,
    derived_available: bool,
    trains: Callable[[Family], bool],
) -> str:
    """Choose the family a type of boxes or shapes trains with when the request names none.

    The one rule of every place that picks a default: the CLI, the Train screen and the Learn buttons of Data
    and Label. Only a family that can train now is taken: the family that derives boxes from a region model of
    the project when that model exists; else the one recommended for the best device; else the first by group
    (Domain last), those that learn from examples before the fine-tuning ones. A family the training
    cannot follow is never taken.

    Args:
        families: the family catalogue.
        probe: the device probe answer.
        annotation_type: the annotation type.
        derived_available: whether the family that derives boxes has a region model to read.
        trains: tells whether the training of the type can follow a family (a detector, a segmenter).

    Returns:
        The family id; the default trainer of the type when none can train now (the training then says why).
    """
    kind = device_kind(best_device(probe))
    ready = [
        item
        for item in families.select(annotation_type)
        if not item.id.startswith(TEST_PREFIX) and _can_train_now(item, probe)
    ]
    derived = [item for item in ready if item.approach == "derived"]
    if derived and derived_available:
        return derived[0].id
    own = sorted(
        (item for item in ready if item.approach != "derived" and trains(item)),
        key=lambda item: _pick_order(item, kind),
    )
    return own[0].id if own else default_trainer(annotation_type)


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
