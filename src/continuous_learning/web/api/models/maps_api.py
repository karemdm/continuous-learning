"""The anomaly map of an image."""

import numpy as np
from fastapi import APIRouter
from pydantic import BaseModel

from continuous_learning.core.errors_ml import NoAnomalyMap
from continuous_learning.core.errors_projects import TypeNotAvailable
from continuous_learning.ml.anomaly.anomaly import Threshold, map_values
from continuous_learning.ml.anomaly.scores import MAPS_FOLDER
from continuous_learning.ml.versions.models import read_card, version_dir
from continuous_learning.ml.versions.versions import suggesting_version
from continuous_learning.projects.project_models import ANOMALY
from continuous_learning.web.api.deps import LabelsDep
from continuous_learning.web.api.projects.projects_api import TYPE_PATH

router = APIRouter(prefix="/api")


class AnomalyMapOut(BaseModel):
    """Answer of ``GET .../maps/{image_id}``: the score map of an image on the fixed scale of its version.

    ``values`` are the patch grid row by row, from 0 (like the median Normal image) to 1 (most different),
    never stretched per image; ``grid`` is ``[rows, columns]``.
    """

    image_id: str
    model: int
    grid: list[int]
    values: list[float]


@router.get(TYPE_PATH + "/maps/{image_id}")
def get_anomaly_map(project_id: str, annotation_type: str, image_id: str, labels: LabelsDep) -> AnomalyMapOut:
    """Give the score map of an image of the anomaly type, from the version that suggests (read only).

    Args:
        project_id: the project.
        annotation_type: the annotation type (``anomaly``).
        image_id: the image.
        labels: the label store.

    Returns:
        The map; 404 ``no_anomaly_map`` with ``reason`` ``kept_to_measure`` for an image kept to measure (it
        never shows a map), ``no_version`` before the first version, ``labeled`` for an image that had a label
        when the version learned (maps are made for the images still to label), ``no_map`` when the version
        did not suggest for another reason; 422 ``type_not_available`` for another type.
    """
    if annotation_type != ANOMALY:
        raise TypeNotAvailable(annotation_type, ANOMALY)
    record = labels.get(project_id, image_id, annotation_type=annotation_type)
    reference = record.reference
    if reference is not None and reference.seen_at is None and record.class_label is None:
        raise NoAnomalyMap(image_id, "kept_to_measure")
    project_dir = labels.projects.path_of(project_id)
    number = suggesting_version(project_dir, annotation_type)
    if number is None:
        raise NoAnomalyMap(image_id, "no_version")
    path = version_dir(project_dir, number) / MAPS_FOLDER / f"{image_id}.npy"
    if not path.is_file():
        raise NoAnomalyMap(image_id, "no_map" if record.class_label is None else "labeled")
    levels = read_card(project_dir, number).get("levels") or {}
    threshold = Threshold(
        levels.get("threshold"), levels.get("median"), int(levels.get("normal_images") or 0)
    )
    patches = np.load(path).astype(np.float64)
    values = map_values(patches, threshold)
    return AnomalyMapOut(
        image_id=image_id,
        model=number,
        grid=[int(size) for size in patches.shape],
        values=[round(float(value), 3) for value in values.reshape(-1)],
    )
