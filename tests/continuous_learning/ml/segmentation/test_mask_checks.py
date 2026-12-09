"""Tests of segmentation.mask_checks."""

import numpy as np
import pytest

from continuous_learning.core.workspace import Workspace
from continuous_learning.data.media.image_records import Candidate
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.detection.finetune_data import open_entries
from continuous_learning.ml.segmentation.mask_checks import check_marked
from continuous_learning.ml.segmentation.mask_predictions import REGIONS_FOLDER
from continuous_learning.ml.segmentation.state import Reading
from continuous_learning.projects.classes import Classes
from continuous_learning.projects.projects import Projects

SEGMENTATION = "segmentation"


@pytest.fixture
def store(tmp_path, make_image):
    """A segmentation project of three images (80 x 60) and two classes."""
    with Workspace.open(tmp_path / "ws") as workspace:
        projects = Projects(workspace)
        images = Images(projects)
        labels = Labels(projects, images)
        classes = Classes(projects, labels.count_class)
        pid = projects.create("Parts", types=[SEGMENTATION]).id
        class_ids = [classes.add(pid, name, annotation_type=SEGMENTATION).id for name in ("Scratch", "Dent")]
        paths = [make_image(tmp_path / "src" / f"{n}.jpg", seed=n, size=(80, 60)) for n in range(3)]
        images.ingest(
            pid, [Candidate(path, path.name, "src") for path in paths], lambda *_: None, lambda: False
        )
        by_name = {record.name: image_id for image_id, record in images.load(pid).items()}
        yield images, labels, pid, class_ids, [by_name[path.name] for path in paths]


def region_file(folder, image_id, class_id):
    """Write the region file of an image where one class covers the top left quarter."""
    probs = np.zeros((1, 4, 4), dtype=np.float16)
    probs[0, :2, :2] = 0.9
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / f"{image_id}.npz", classes=np.array([class_id]), probs=probs)


def test_the_images_marked_empty_are_read_one_by_one_and_only_a_contradiction_is_flagged(store, tmp_path):
    images, labels, pid, class_ids, ids = store
    empty, partly, missing = ids
    labels.set_shapes(pid, empty, [], 0, annotation_type=SEGMENTATION, complete=True)
    labels.set_shapes(pid, partly, [], 0, annotation_type=SEGMENTATION, absent=[class_ids[1]])
    labels.set_shapes(pid, missing, [], 0, annotation_type=SEGMENTATION, complete=True)
    folder = tmp_path / "out" / REGIONS_FOLDER
    region_file(folder, empty, class_ids[0])
    region_file(folder, partly, class_ids[0])  # a class that is not marked absent there
    reading = Reading("region_probs", REGIONS_FOLDER, class_ids, 0.3, 0.5, 0.5, {}, True)
    entries = open_entries(labels, pid, SEGMENTATION)
    asked = (images, labels, pid, SEGMENTATION, reading, folder, ids, entries, 0.5)
    quiet = check_marked(*asked, 2, "j1", False)
    assert quiet == {"images": 2, "found": 1}
    assert labels.get(pid, empty, annotation_type=SEGMENTATION).suggestions == ()
    assert check_marked(*asked, 2, "j1", True) == quiet
    (flagged,) = labels.get(pid, empty, annotation_type=SEGMENTATION).suggestions
    assert (flagged["kind"], flagged["class"], flagged["check"], flagged["level"]) == (
        "region",
        class_ids[0],
        True,
        "likely",
    )
    assert labels.get(pid, partly, annotation_type=SEGMENTATION).suggestions == ()
    assert labels.get(pid, missing, annotation_type=SEGMENTATION).suggestions == ()
