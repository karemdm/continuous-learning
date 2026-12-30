"""Switch the role of images: keep them to measure, or teach with them.

Without ``confirm`` nothing changes and the answer says what would. With it the labels move (a taught image
becomes a reference label, a reference label becomes the image's class) and the roles are stamped as changed
(``roles.record_role_change``, with the images kept to measure after it), so the measure of a version of that
type made before is flagged ``measure_not_comparable`` when it graded another set.
"""

from collections.abc import Collection, Sequence
from dataclasses import dataclass, field

from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.curation.roles import record_role_change
from continuous_learning.ml.versions.models import list_cards

MEASURE = "measure"
TEACH = "teach"


@dataclass(frozen=True)
class RoleSwitch:
    """What a role switch changes, or changed.

    Attributes:
        applied: whether the labels moved.
        changes: the images that change (before) or changed (after).
        versions: the numbers of the versions whose measure stops being comparable.
        leaving_measure: for ``teach``, the images that leave the set kept to measure; 0 for ``measure``.
        failed: once applied, the images that could not change, with the code of the reason.
    """

    applied: bool
    changes: int
    versions: list[int]
    leaving_measure: int
    failed: list[tuple[str, str]] = field(default_factory=list)


def switch_roles(
    labels: Labels,
    project_id: str,
    annotation_type: str,
    known: Collection[str],
    ids: Sequence[str],
    role: str,
    confirm: bool,
) -> RoleSwitch:
    """Keep images to measure (``measure``) or teach with them (``teach``).

    Only a labeled image can be kept to measure; an image not in ``known`` or already in the role is left out.

    Args:
        labels: the label store.
        project_id: the project.
        annotation_type: the annotation type.
        known: the ids of the active images of the project.
        ids: the images asked (a repeated id counts once).
        role: ``measure`` or ``teach``.
        confirm: True to move the labels; False only says what would change.

    Returns:
        The switch; not applied without ``confirm`` or when no image changes.
    """
    wanted = [item for item in dict.fromkeys(ids) if item in known]
    measure = labels.reference_ids(project_id, annotation_type)
    teaching = labels.labeled_ids(project_id, annotation_type) - measure
    changing = [item for item in wanted if item in (measure if role == TEACH else teaching)]
    folder = labels.projects.path_of(project_id)
    versions = [int(card["number"]) for card in list_cards(folder, annotation_type)]
    leaving = len(changing) if role == TEACH else 0
    if not confirm or not changing:
        return RoleSwitch(False, len(changing), versions, leaving)
    if role == MEASURE:
        report = labels.reserve(project_id, changing, annotation_type=annotation_type)
    else:
        report = labels.promote_reference(project_id, changing, annotation_type=annotation_type)
    if report.updated:
        record_role_change(folder, annotation_type, labels.reference_ids(project_id, annotation_type))
    failed = [(item.image_id, item.code) for item in report.failed]
    return RoleSwitch(True, len(report.updated), versions, leaving, failed)
