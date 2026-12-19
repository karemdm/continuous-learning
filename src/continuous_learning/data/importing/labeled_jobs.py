"""The skeleton shared by the imports with labels: classes, boxes, and polygons and masks.

Every import with labels runs the same job: the purpose is checked before anything is created, the images are
ingested as any import does, then a step of each type sets their labels (``_label_all`` of
``labeled_import.py``, ``box_import.py`` and ``shape_import.py``). The result adds ``labels`` to the one of
``import_images``; the keys every type shares are built here (``outcome_counts``, ``kept_lists`` and, for
the types read from an annotation file, ``annotated_result``), and so are the parameters the job shows
(``labeled_params``).
"""

from collections import Counter
from collections.abc import Callable, Sequence
from functools import partial
from typing import Protocol

from continuous_learning.core.errors_labels import InvalidRequest
from continuous_learning.core.job_entry import JobContext
from continuous_learning.core.phases import IMAGES, stage_progress
from continuous_learning.core.storage import JsonObject
from continuous_learning.data.importing.classification.labeled_plan import (
    CONFLICTS_KEPT,
    KEEP,
    MISSING_KEPT,
    REPLACE,
)
from continuous_learning.data.importing.jobs import place_in_task, target_params
from continuous_learning.data.importing.reference_split import PURPOSES
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.checks.scan import issue_counts
from continuous_learning.labeling.classes.constants import KEPT, REPLACED, SAME, SET
from continuous_learning.labeling.labels import Labels
from continuous_learning.projects.image_records import Candidate, ImportReport
from continuous_learning.projects.tasks import ImportTarget


class AnnotatedPlan(Protocol):
    """What the result needs of the plan of an import read from an annotation file (boxes or shapes)."""

    @property
    def format(self) -> str:
        """The format read."""

    @property
    def annotation_type(self) -> str:
        """The annotation type the labels go to."""

    @property
    def purpose(self) -> str:
        """``teach_some``, ``measure_all`` or ``teach_all``."""

    @property
    def per_class(self) -> int:
        """Images per class that teach, for ``teach_some``."""

    @property
    def seed(self) -> int:
        """The seed of the draw."""

    @property
    def all_listed(self) -> bool:
        """True when the files list every object of each image."""

    @property
    def skipped(self) -> int:
        """Objects whose name is ignored."""

    @property
    def created(self) -> tuple[str, ...]:
        """Names of the classes created for this import."""

    @property
    def replace_existing(self) -> bool:
        """True to replace a different label an image already has."""

    @property
    def missing(self) -> list[str]:
        """Images the source listed that were not found."""

    @property
    def unlisted(self) -> int:
        """Images with no label file."""


class AnnotatedTally(Protocol):
    """What the result needs of what the labelling step of boxes or shapes counted."""

    @property
    def outcomes(self) -> Counter[str]:
        """Images by outcome and role."""

    @property
    def complete(self) -> int:
        """Images marked complete."""

    @property
    def refused(self) -> Counter[str]:
        """Objects refused, by reason."""

    @property
    def items(self) -> list[JsonObject]:
        """The first refused objects with their image."""

    @property
    def conflicts(self) -> list[JsonObject]:
        """The images that had another label."""


type LabelStep[Tally] = Callable[[dict[int, str], JobContext], tuple[Tally, bool]]


def check_purpose(purpose: str, per_class: int) -> None:
    """Refuse a purpose or a count of images per class that no import accepts.

    Args:
        purpose: ``teach_some``, ``measure_all`` or ``teach_all``.
        per_class: images per class that teach, for ``teach_some``.

    Raises:
        InvalidRequest: if ``purpose`` is not one of ``PURPOSES`` or ``per_class`` is less than 1.
    """
    if purpose not in PURPOSES or per_class < 1:
        raise InvalidRequest("purpose" if purpose not in PURPOSES else "per_class")


def ingest_then_label[Tally](
    images: Images,
    project_id: str,
    candidates: Sequence[Candidate],
    target: ImportTarget | None,
    context: JobContext,
    label: LabelStep[Tally],
) -> tuple[ImportReport, Tally]:
    """Ingest the images of an import, then run the labelling step of its type on the ones resolved.

    A cancel stops either step; what was imported and labelled before it is kept, and the report says it was
    cancelled.

    Args:
        images: the image store.
        project_id: the project to import into.
        candidates: the image files of the import.
        target: the task that gets the new images (the duplicates keep their task).
        context: the context of the job.
        label: the step that labels the images, given the image id of each candidate and the context; it
            returns what it counted and True when it was cancelled.

    Returns:
        The report of the import and what the labelling step counted.

    Raises:
        ProjectNotFound: if the project is gone by now.
        DiskFull: if the disk has no space left.
    """
    report = images.ingest(
        project_id,
        list(candidates),
        stage_progress(context, IMAGES),
        context.cancelled,
        0,
        False,
        partial(place_in_task, project_id, target),
    )
    tally, stopped = label(report.resolved, context)
    report.cancelled = report.cancelled or stopped
    return report, tally


def outcome_counts(outcomes: Counter[str]) -> JsonObject:
    """The images of an import with labels by outcome and role, as every type reports them.

    Args:
        outcomes: images by outcome and role, as the labelling step counted them.

    Returns:
        ``set``, ``replaced``, ``kept``, ``same``, ``unlabeled``, ``in_import``, ``taught`` and ``reference``.
    """
    return {
        "set": outcomes[SET],
        "replaced": outcomes[REPLACED],
        "kept": outcomes[KEPT],
        "same": outcomes[SAME],
        "unlabeled": outcomes["unlabeled"],
        "in_import": outcomes["in_import"],
        "taught": outcomes["taught"],
        "reference": outcomes["reference"],
    }


def kept_lists(conflicts: list[JsonObject], missing: list[str]) -> JsonObject:
    """The first conflicts and missing files of an import, with the count of the ones left out.

    Args:
        conflicts: the images that had another label.
        missing: the images the source listed that were not found.

    Returns:
        ``conflicts``, ``conflicts_omitted``, ``missing``, ``missing_omitted`` and ``missing_count``.
    """
    return {
        "conflicts": conflicts[:CONFLICTS_KEPT],
        "conflicts_omitted": max(0, len(conflicts) - CONFLICTS_KEPT),
        "missing": missing[:MISSING_KEPT],
        "missing_omitted": max(0, len(missing) - MISSING_KEPT),
        "missing_count": len(missing),
    }


def annotated_result(
    labels: Labels, project_id: str, plan: AnnotatedPlan, tally: AnnotatedTally, report: ImportReport
) -> JsonObject:
    """The ``labels`` of the result shared by the imports of boxes and of polygons and masks.

    Args:
        labels: the label store.
        project_id: the project imported into.
        plan: the plan of the import.
        tally: what the labelling step counted.
        report: the report of the import.

    Returns:
        The keys both types report; each adds its own (the objects written, the flags...).
    """
    return {
        "format": plan.format,
        **outcome_counts(tally.outcomes),
        "purpose": plan.purpose,
        "per_class": plan.per_class,
        "seed": plan.seed,
        "complete": tally.complete,
        "all_listed": plan.all_listed,
        "refused": dict(tally.refused),
        "refused_items": tally.items,
        "refused_omitted": max(0, sum(tally.refused.values()) - len(tally.items)),
        "skipped": plan.skipped,
        "classes_created": list(plan.created),
        "replace": plan.replace_existing,
        **kept_lists(tally.conflicts, plan.missing),
        "unlisted": plan.unlisted,
        "geometry": issue_counts(labels, project_id, plan.annotation_type, report.resolved.values()),
    }


def labeled_params(
    params: dict[str, str | int],
    target: ImportTarget | None,
    annotation_type: str,
    replace_existing: bool,
    purpose: str,
    per_class: int,
    seed: int,
) -> dict[str, str | int]:
    """What the interface shows about a job that imports images with their labels.

    Args:
        params: what the caller shows (``source``, ``path``...).
        target: the task that gets the new images.
        annotation_type: the annotation type the labels go to.
        replace_existing: True to replace a different label an image already has.
        purpose: ``teach_some``, ``measure_all`` or ``teach_all``.
        per_class: images per class that teach, for ``teach_some``.
        seed: the seed of the draw.

    Returns:
        ``params`` with the task, ``labeled``, ``type``, ``conflicts`` and the split.
    """
    return {
        **params,
        **target_params(target),
        "labeled": 1,
        "type": annotation_type,
        "conflicts": REPLACE if replace_existing else KEEP,
        "purpose": purpose,
        "per_class": per_class,
        "seed": seed,
    }
