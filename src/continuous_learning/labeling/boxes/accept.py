"""Accept the Likely suggestions of a scope as a light job ("Accept as they are").

The job answers every Likely suggestion of the images pending review with the batch action: the boxes are
written as ``accepted_batch`` (reviewed, never examples) or, when the person ticked "Also use as examples",
with the explicit ``use_as_example`` flag. Masks and regions are always ``accepted_batch`` (a region becomes
one mask object per connected part) and never examples, and so is the suggested class of a whole image
(it teaches only when the project counts batch-accepted labels). One image is one atomic write
(``Labels.review``); an image that cannot be written (it changed meanwhile, a class is marked "not here") is
skipped and listed with its reason, and the others go on. The images a person marked wrong in the sample are
left out and stay pending review; the suggestions a person marked right in it are written ``confirmed``, as a
single Accept writes them, so they teach. The sample is bound to the runs it was drawn from: an image whose
Likely suggestion now comes from another run (a newer version replaced it) is skipped with
``sample_changed``, and a suggestion marked right counts as checked only while it is the one drawn. A cancel
stops between two images and keeps what was written. The result lists the images written with their new
revision, so the batch can be undone image by image (``undo_accepted``) while nobody changed them since.
"""

from collections.abc import Collection, Sequence

from continuous_learning.core.errors import AppError
from continuous_learning.core.errors_ml import SampleChanged
from continuous_learning.core.job_entry import JobContext
from continuous_learning.core.storage import JsonObject
from continuous_learning.labeling.classes.constants import IMAGE_CLASS_TYPES, SHAPE_TYPES
from continuous_learning.labeling.classes.review import ACCEPT, LIKELY, ReviewOp
from continuous_learning.labeling.labels import Labels

ACCEPT_LIKELY = "box_accept_likely"
ACCEPT_LIKELY_MASKS = "mask_accept_likely"
ACCEPT_LIKELY_CLASSES = "class_accept_likely"

# The suggestions pending review, ``[(image_id, suggestions)]``: a ``batch.Pool`` that can be indexed and kept
PendingPool = list[tuple[str, tuple[JsonObject, ...]]]


def pending_pool(
    labels: Labels, project_id: str, annotation_type: str, only: Sequence[str] | None
) -> PendingPool:
    """Read the suggestions of the images pending review that a batch counts, samples and accepts.

    Args:
        labels: the label store.
        project_id: the project.
        annotation_type: the annotation type (of boxes, of polygons and masks, or of a class of the image).
        only: only these image ids (a task or a job), or None for the whole project.

    Returns:
        ``[(image_id, suggestions)]`` in import order: the suggested boxes, the masks and regions, or the one
        suggested class of the image.
    """
    if annotation_type in SHAPE_TYPES:
        return labels.pending_mask_suggestions(project_id, annotation_type, only)
    if annotation_type in IMAGE_CLASS_TYPES:
        return labels.pending_class_suggestions(project_id, annotation_type, only)
    return labels.pending_box_suggestions(project_id, annotation_type, only)


def has_likely(pool: PendingPool, leave_out: Collection[str] = frozenset()) -> bool:
    """Tell whether a batch accept would find anything to accept.

    Args:
        pool: the suggestions of the images pending review (``pending_pool``).
        leave_out: images not to accept.

    Returns:
        True when an image not left out has a Likely suggestion.
    """
    return any(
        item.get("level") == LIKELY
        for image_id, suggestions in pool
        if image_id not in leave_out
        for item in suggestions
    )


def job_kind(annotation_type: str) -> str:
    """Name the job that accepts the Likely suggestions of an annotation type.

    Args:
        annotation_type: the annotation type.

    Returns:
        ``mask_accept_likely``, ``class_accept_likely`` or ``box_accept_likely``.
    """
    if annotation_type in SHAPE_TYPES:
        return ACCEPT_LIKELY_MASKS
    return ACCEPT_LIKELY_CLASSES if annotation_type in IMAGE_CLASS_TYPES else ACCEPT_LIKELY


def run_accept_likely(
    labels: Labels,
    project_id: str,
    annotation_type: str,
    only: Sequence[str] | None,
    use_as_example: bool,
    context: JobContext,
    *,
    leave_out: Collection[str] = frozenset(),
    checked: Collection[tuple[str, str, str | None]] = frozenset(),
    runs: Collection[str] | None = None,
) -> JsonObject:
    """Accept the Likely suggestions of the images of a scope (the function the scheduler calls).

    Args:
        labels: the label store.
        project_id: the project.
        annotation_type: the annotation type (of boxes, of polygons and masks, or of a class of the image).
        only: only these image ids (a task or a job), or None for the whole project.
        use_as_example: True for the explicit opt-in that the accepted boxes also teach (boxes only).
        context: the job context.
        leave_out: images not to accept (marked wrong in the sample): they stay pending review.
        checked: ``(image_id, suggestion id, run)`` of the suggestions marked right in the sample: written
            ``confirmed`` (they teach) while the stored suggestion still comes from that run, the rest of the
            batch ``accepted_batch``.
        runs: the runs the Likely suggestions of the scope came from when the sample was drawn; an image
            whose Likely suggestion comes from another run is skipped with ``sample_changed``. None skips
            the check (nothing was sampled).

    Returns:
        ``{accepted, images, written: [{image_id, rev}], skipped: [{image_id, code}], cancelled}``.
    """
    pool = [
        entry
        for entry in pending_pool(labels, project_id, annotation_type, only)
        if entry[0] not in leave_out
    ]
    accepted = 0
    written: list[JsonObject] = []
    skipped: list[JsonObject] = []
    for done, (image_id, suggestions) in enumerate(pool):
        if context.cancelled():
            break
        context.progress(done, len(pool))
        likely = [item for item in suggestions if item.get("level") == LIKELY]
        if not likely:
            continue
        run = str(likely[0]["run"]) if likely[0].get("run") else None
        try:
            if runs is not None and run not in runs:
                raise SampleChanged()
            record = labels.get(project_id, image_id, annotation_type=annotation_type)
            after = labels.review(
                project_id,
                image_id,
                record.rev,
                [
                    ReviewOp(str(item["id"]), ACCEPT, checked=(image_id, str(item["id"]), run) in checked)
                    for item in likely
                ],
                batch=True,
                annotation_type=annotation_type,
                run=run,
                use_as_example=use_as_example,
            )
        except AppError as error:
            skipped.append({"image_id": image_id, "code": error.code})
            continue
        accepted += len(likely)
        written.append({"image_id": image_id, "rev": after.rev})
    context.progress(len(pool), len(pool))
    return {
        "accepted": accepted,
        "images": len(written),
        "written": written,
        "skipped": skipped,
        "cancelled": context.cancelled(),
    }


def undo_accepted(
    labels: Labels, project_id: str, annotation_type: str, written: Sequence[tuple[str, int]]
) -> JsonObject:
    """Take back a batch accept: each image it wrote is pending review again, unless it changed since.

    Args:
        labels: the label store.
        project_id: the project.
        annotation_type: the annotation type.
        written: ``(image_id, rev)`` of each image the batch wrote, with the revision it left.

    Returns:
        ``{undone, skipped: [{image_id, code}]}``: an image changed since (or no longer listed) is skipped
        with the reason and keeps its label.
    """
    undone = 0
    skipped: list[JsonObject] = []
    for image_id, rev in written:
        try:
            labels.undo_review(project_id, image_id, rev, annotation_type=annotation_type)
        except AppError as error:
            skipped.append({"image_id": image_id, "code": error.code})
            continue
        undone += 1
    return {"undone": undone, "skipped": skipped}
