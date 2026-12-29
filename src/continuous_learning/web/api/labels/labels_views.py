"""What a screen shows of the labels: the JSON of a label, a batch, a review and the summaries."""

from dataclasses import asdict

from continuous_learning.labeling.boxes.status import StatusCounts, box_status
from continuous_learning.labeling.classes.constants import OBJECT_TYPES
from continuous_learning.labeling.classes.records import ClassLabel, LabelRecord
from continuous_learning.labeling.classes.review import ReviewCounts, rejects_none
from continuous_learning.labeling.classes.summaries import BulkReport, LabelSummary, ReferenceSummary
from continuous_learning.ml.measure.measure import FLOOR_PER_CLASS
from continuous_learning.web.api.labels.labels_schemas import (
    NONE_KIND,
    SHAPED_KINDS,
    BulkFailureOut,
    BulkOut,
    ClassLabelOut,
    LabelOut,
    ReferenceOut,
    RejectionOut,
    ReviewOut,
    ScopeOut,
    StatusOut,
    SummaryOut,
)


def class_label_out(item: ClassLabel) -> ClassLabelOut:
    """Turn the class of an image into its JSON shape.

    Args:
        item: the class label.

    Returns:
        The response model.
    """
    return ClassLabelOut(
        class_id=item.class_id, source=item.source, at=item.at, via=item.via, origin=item.origin
    )


def label_out(record: LabelRecord) -> LabelOut:
    """Turn a label of the domain into its JSON shape.

    Args:
        record: the label.

    Returns:
        The response model; ``suggestions`` is empty while the image is kept to measure (it has a reference no
        person has seen), so this route never gives the guess before "Show suggestion"
        (``GET .../suggestions/{image_id}?include_reference=true``).
    """
    item = record.class_label
    held = record.reference_hidden()
    return LabelOut(
        image_id=record.image_id,
        type=record.annotation_type,
        rev=record.rev,
        state=record.state,
        class_id=None if item is None else item.class_id,
        source=None if item is None else item.source,
        image_classes=[class_label_out(entry) for entry in record.image_classes],
        objects=list(record.objects),
        suggestions=[] if held else list(record.suggestions),
        updated=record.updated,
        has_reference=record.reference is not None,
        complete=record.complete,
        absent=list(record.absent),
        status=box_status(record.entry()) if record.annotation_type in OBJECT_TYPES else None,
        history=list(record.history),
        rejected=[
            RejectionOut(
                class_id=str(item["class"]),
                model=item.get("model"),
                at=item.get("rejected_at"),
                forgotten_at=item.get("forgotten_at"),
                kind=NONE_KIND if rejects_none(item) else str(item.get("kind", "class")),
                bbox=[float(value) for value in item["bbox"]] if item.get("kind") in SHAPED_KINDS else None,
            )
            for item in record.rejected_suggestions
            if item.get("kind", "class") in ("class", "box", *SHAPED_KINDS)
            and isinstance(item.get("class"), str)
        ],
    )


def bulk_out(report: BulkReport) -> BulkOut:
    """Turn a bulk report into its JSON shape.

    Args:
        report: the report.

    Returns:
        The response model.
    """
    return BulkOut(
        updated=list(report.updated),
        failed=[BulkFailureOut(image_id=f.image_id, code=f.code, params=f.params) for f in report.failed],
    )


def reference_out(summary: ReferenceSummary) -> ReferenceOut:
    """Turn the counts of the references into their JSON shape.

    Args:
        summary: the counts.

    Returns:
        The response model.
    """
    return ReferenceOut(
        total=summary.total,
        per_class=summary.per_class,
        seen=summary.seen,
        paired=summary.paired,
        agree=summary.agree,
        floor=FLOOR_PER_CLASS,
    )


def review_out(counts: ReviewCounts, model: int | None = None, orphaned: bool = False) -> ReviewOut:
    """Turn the counts of the review into their JSON shape.

    Args:
        counts: the counts.
        model: the version the suggestions come from, or None.
        orphaned: True when images wait for review but that version no longer exists.

    Returns:
        The response model.
    """
    return ReviewOut(
        total=counts.total,
        to_label=counts.to_label,
        to_review=counts.to_review,
        labeled=counts.labeled,
        likely=counts.likely,
        uncertain=counts.uncertain,
        dont_know=counts.dont_know,
        held_back=counts.held_back,
        batch_accepted=counts.batch_accepted,
        kept=counts.kept,
        check=counts.check,
        unseen=counts.unseen,
        model=model,
        orphaned=orphaned,
    )


def summary_out(
    summary: LabelSummary,
    review: ReviewCounts | None = None,
    status: StatusCounts | None = None,
    model: int | None = None,
    orphaned: bool = False,
    scope: LabelSummary | None = None,
) -> SummaryOut:
    """Turn the counts into their JSON shape.

    Args:
        summary: the counts.
        review: the counts of the review in the scope asked, or None.
        status: the counts of the states of boxes in the same scope, or None for a type that is not of boxes.
        model: the version the suggestions come from (``suggestions.model``), or None.
        orphaned: True when images wait for review but that version no longer exists
            (``suggestions.orphaned``).
        scope: the counts of the task or the job asked, or None for the whole project.

    Returns:
        The response model.
    """
    return SummaryOut(
        type=summary.annotation_type,
        total_images=summary.total_images,
        labeled=summary.labeled,
        unlabeled=summary.unlabeled,
        per_class=summary.per_class,
        reference=reference_out(summary.reference),
        damaged=list(summary.damaged),
        boxes_per_class=summary.boxes_per_class,
        complete=summary.complete,
        teaching_per_class=summary.teaching_per_class,
        suggestions=None if review is None else review_out(review, model, orphaned),
        status=None if status is None else StatusOut(**asdict(status)),
        scope=None if scope is None else scope_out(scope),
    )


def scope_out(summary: LabelSummary) -> ScopeOut:
    """Turn the counts of a task or a job into their JSON shape.

    Args:
        summary: the counts of the images of the scope.

    Returns:
        The response model.
    """
    return ScopeOut(
        total_images=summary.total_images,
        labeled=summary.labeled,
        per_class=summary.per_class,
        references=summary.reference.total,
    )
