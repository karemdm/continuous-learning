"""Accept the Likely suggested boxes, masks and regions of a scope as a light job ("Accept as they are").

The job answers every Likely suggestion of the images pending review with the batch action: the boxes are
written as ``accepted_batch`` (reviewed, never examples) or, when the person ticked "Also use as examples",
with the explicit ``use_as_example`` flag. Masks and regions are always ``accepted_batch`` (a region becomes
one mask object per connected part) and never examples. One image is one atomic write (``Labels.review``);
an image that cannot be written (it changed meanwhile, a class is marked "not here") is skipped and listed
with its reason, and the others go on. A cancel stops between two images and keeps what was written.
"""

from collections.abc import Sequence

from continuous_learning.core.errors import AppError
from continuous_learning.core.scheduler import JobContext
from continuous_learning.core.storage import JsonObject
from continuous_learning.labeling.classes.constants import SHAPE_TYPES
from continuous_learning.labeling.classes.review import ACCEPT, LIKELY, ReviewOp
from continuous_learning.labeling.labels import Labels

ACCEPT_LIKELY = "box_accept_likely"
ACCEPT_LIKELY_MASKS = "mask_accept_likely"


def run_accept_likely(
    labels: Labels,
    project_id: str,
    annotation_type: str,
    only: Sequence[str] | None,
    use_as_example: bool,
    context: JobContext,
) -> JsonObject:
    """Accept the Likely suggestions of the images of a scope (the function the scheduler calls).

    Args:
        labels: the label store.
        project_id: the project.
        annotation_type: the annotation type (of boxes, or of polygons and masks).
        only: only these image ids (a task or a job), or None for the whole project.
        use_as_example: True for the explicit opt-in that the accepted boxes also teach (boxes only).
        context: the job context.

    Returns:
        ``{accepted, images, skipped: [{image_id, code}], cancelled}``.
    """
    pool = (
        labels.pending_mask_suggestions(project_id, annotation_type, only)
        if annotation_type in SHAPE_TYPES
        else labels.pending_box_suggestions(project_id, annotation_type, only)
    )
    accepted = 0
    images = 0
    skipped: list[JsonObject] = []
    for done, (image_id, suggestions) in enumerate(pool):
        if context.cancelled():
            break
        context.progress(done, len(pool))
        likely = [item for item in suggestions if item.get("level") == LIKELY]
        if not likely:
            continue
        try:
            record = labels.get(project_id, image_id, annotation_type=annotation_type)
            labels.review(
                project_id,
                image_id,
                record.rev,
                [ReviewOp(str(item["id"]), ACCEPT) for item in likely],
                batch=True,
                annotation_type=annotation_type,
                run=str(likely[0].get("run")) if likely[0].get("run") else None,
                use_as_example=use_as_example,
            )
        except AppError as error:
            skipped.append({"image_id": image_id, "code": error.code})
            continue
        accepted += len(likely)
        images += 1
    context.progress(len(pool), len(pool))
    return {"accepted": accepted, "images": images, "skipped": skipped, "cancelled": context.cancelled()}
