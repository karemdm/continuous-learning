"""Without a negative signal a missing box is unknown, never a negative (family contract 2.4, open world).

The dataset view of a type of boxes lists an image only when it has a support box, the ``complete`` mark or a
class marked absent, and ``complete`` is given only when every box of the image is part of the support.
"""

import pytest

from continuous_learning.core.storage import write_json
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.images import ImageRecord, Images
from continuous_learning.labeling.boxes import BoxInput, dataset_item
from continuous_learning.labeling.labels import REVIEWED_SOURCES, Labels
from continuous_learning.projects.classes import Classes
from continuous_learning.projects.projects import Projects

IMAGES = [f"{number:016x}" for number in range(1, 6)]
BOX = [0.1, 0.1, 0.5, 0.5]


@pytest.fixture
def setup(tmp_path):
    with Workspace.open(tmp_path / "ws") as workspace:
        projects = Projects(workspace)
        project = projects.create("P", types=["detection"])
        classes = Classes(projects)
        classes.add(project.id, "Crack", annotation_type="detection")
        classes.add(project.id, "Void", annotation_type="detection")
        records = {
            item: ImageRecord(item, f"{item}.jpg", (), ".jpg", "x", 1, 100, 100, "2026-01-01", "g")
            for item in IMAGES
        }
        write_json(
            projects.path_of(project.id) / "images.json",
            {"format_version": 1, "images": {key: record.to_json() for key, record in records.items()}},
        )
        yield Labels(projects, Images(projects)), project.id


def test_an_image_without_complete_or_absent_never_gives_negatives(setup):
    labels, pid = setup
    labels.set_boxes(pid, IMAGES[0], [BoxInput(None, "c001", BOX)], 0)  # boxes, not complete
    labels.set_boxes(pid, IMAGES[1], [], 0, complete=True)  # nothing here: all background
    labels.set_boxes(pid, IMAGES[2], [], 0, absent=["c002"])  # no Void here, the rest unknown
    labels.set_boxes(pid, IMAGES[3], [BoxInput(None, "c001", BOX)], 0)
    labels.set_boxes(pid, IMAGES[3], [], 1)  # boxes removed again: unknown, not a negative
    view = {line["image_id"]: line for line in labels.box_dataset(pid)}
    assert set(view) == {IMAGES[0], IMAGES[1], IMAGES[2]}  # IMAGES[3] and IMAGES[4] are unknown
    assert view[IMAGES[0]]["complete"] is False and view[IMAGES[0]]["absent"] == []
    assert view[IMAGES[1]] == {"image_id": IMAGES[1], "objects": [], "absent": [], "complete": True}
    assert view[IMAGES[2]]["complete"] is False and view[IMAGES[2]]["absent"] == ["c002"]


def test_complete_is_dropped_when_a_box_of_the_image_is_not_an_example():
    objects = [
        {"kind": "box", "class": "c001", "bbox": BOX, "source": "human"},
        {"kind": "box", "class": "c001", "bbox": BOX, "source": "accepted_batch"},
    ]
    line = dataset_item("a" * 16, objects, True, [], REVIEWED_SOURCES)
    assert line is not None and line["complete"] is False and len(line["objects"]) == 1
    both = dataset_item("a" * 16, objects, True, [], REVIEWED_SOURCES | {"accepted_batch"})
    assert both is not None and both["complete"] is True and len(both["objects"]) == 2
    assert dataset_item("a" * 16, objects[1:], False, [], REVIEWED_SOURCES) is None
