"""Routes that turn the masks paired with the images into polygons and masks of a segmentation type.

``GET .../types/{type}/paired-masks`` lists the pixel values of the paired masks of the project with the
number of images that have each, so the person can map each value to a class. ``POST`` the same path with
that mapping and the choice of what teaches (``purpose``, as for an import with boxes) queues an
``import_images`` job (202) whose result carries the counts (see ``data.importing.mask_import``).
"""

from typing import Literal

from fastapi import APIRouter, status
from pydantic import BaseModel, Field

from continuous_learning.core.errors_labels import InvalidRequest
from continuous_learning.data.importing.classification.labeled_plan import REPLACE
from continuous_learning.data.importing.segmentation.mask_import import submit_label_masks, values_found
from continuous_learning.labeling.classes.filters import ensure_shape_type
from continuous_learning.projects.project_models import require_type
from continuous_learning.web.api.images.images_api import ImagesDep
from continuous_learning.web.api.imports.labeled_import_api import Purpose
from continuous_learning.web.api.labels.labels_api import LabelsDep
from continuous_learning.web.api.projects.projects_api import TYPE_PATH, ProjectsDep
from continuous_learning.web.api.system.jobs_api import JobOut, SchedulerDep, job_out

router = APIRouter(prefix="/api")

VALUES_MAX = 256  # most pixel values a mapping may name
VALUE_MAX = (1 << 24) - 1  # the largest value a mask file gives (a colour ``r<<16 | g<<8 | b``)


class ValueOut(BaseModel):
    """A pixel value found in the paired masks and the number of images that have it."""

    value: int
    images: int


class PairedMasksOut(BaseModel):
    """The pixel values of the paired masks of a project."""

    type: str
    values: list[ValueOut]


class ValueIn(BaseModel):
    """A pixel value and the class it stands for."""

    value: int = Field(ge=0, le=VALUE_MAX)
    class_id: str


class PairedMasksApply(Purpose):
    """Body of the apply: the class of each value (the others are background), conflicts and purpose."""

    values: list[ValueIn] = Field(min_length=1, max_length=VALUES_MAX)
    conflicts: Literal["keep", "replace"] = "keep"


@router.get(TYPE_PATH + "/paired-masks")
def paired_masks(
    project_id: str, annotation_type: str, projects: ProjectsDep, images: ImagesDep
) -> PairedMasksOut:
    """List the pixel values of the masks that came paired with the images.

    Args:
        project_id: the project id.
        annotation_type: a type of polygons and masks.
        projects: the project store.
        images: the image store.

    Returns:
        Each value with the number of images whose mask has it, smallest value first.
    """
    require_type(projects.get(project_id), annotation_type)
    ensure_shape_type(annotation_type)
    found = values_found(images, project_id)
    return PairedMasksOut(
        type=annotation_type, values=[ValueOut(value=value, images=count) for value, count in found.items()]
    )


@router.post(TYPE_PATH + "/paired-masks", status_code=status.HTTP_202_ACCEPTED)
def label_from_paired_masks(
    project_id: str,
    annotation_type: str,
    body: PairedMasksApply,
    images: ImagesDep,
    labels: LabelsDep,
    scheduler: SchedulerDep,
) -> JobOut:
    """Queue the job that labels the images from their paired masks.

    Args:
        project_id: the project id.
        annotation_type: a type of polygons and masks.
        body: ``values`` (the class of each pixel value; a value given twice is refused), ``conflicts``
            (``keep`` or ``replace`` a different label an image already has) and ``purpose`` with
            ``per_class`` and ``seed`` (``teach_some`` by default: ``per_class`` images per class teach, the
            rest is kept as a hidden reference to measure; ``measure_all``; ``teach_all``).
        images: the image store.
        labels: the label store.
        scheduler: the job queue.

    Returns:
        The queued ``import_images`` job (202).

    Raises:
        InvalidRequest: (422) if a value is given twice.
    """
    classes = {item.value: item.class_id for item in body.values}
    if len(classes) != len(body.values):
        raise InvalidRequest("values")
    job = submit_label_masks(
        scheduler,
        images,
        labels,
        project_id,
        annotation_type,
        classes,
        body.purpose,
        body.per_class,
        body.seed,
        body.conflicts == REPLACE,
    )
    return job_out(job)
