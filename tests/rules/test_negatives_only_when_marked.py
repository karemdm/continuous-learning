"""Without a negative signal a missing box is unknown, never a negative (family contract 2.4, open world).

The dataset view of a type of boxes lists an image only when it is marked ``complete`` (Complete, No object):
an In progress image (boxes or a class marked absent, not complete) may miss objects, which would be taught as
background, so it never reaches detection training. ``complete`` is given only when every box of the image is
part of the support.
"""

import pytest

from continuous_learning.core.storage import write_json
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.media.image_records import ImageRecord
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.boxes.boxes import BoxInput, dataset_item
from continuous_learning.labeling.classes.constants import REVIEWED_SOURCES
from continuous_learning.labeling.labels import Labels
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


def test_an_in_progress_image_never_reaches_the_detection_dataset(setup):
    labels, pid = setup
    labels.set_boxes(pid, IMAGES[0], [BoxInput(None, "c001", BOX)], 0)  # boxes, not complete: In progress
    labels.set_boxes(pid, IMAGES[1], [], 0, complete=True)  # nothing here: No object, all background
    labels.set_boxes(pid, IMAGES[2], [], 0, absent=["c002"])  # no Void here, the rest unknown: In progress
    labels.set_boxes(pid, IMAGES[3], [BoxInput(None, "c001", BOX)], 0)
    labels.set_boxes(pid, IMAGES[3], [], 1)  # boxes removed again: unknown, not a negative
    labels.set_boxes(pid, IMAGES[4], [BoxInput(None, "c001", BOX)], 0, complete=True)  # Complete
    view = {line["image_id"]: line for line in labels.box_dataset(pid)}
    assert set(view) == {IMAGES[1], IMAGES[4]}  # the other three are In progress or unknown
    assert view[IMAGES[1]] == {"image_id": IMAGES[1], "objects": [], "absent": [], "complete": True}
    assert view[IMAGES[4]]["complete"] is True and len(view[IMAGES[4]]["objects"]) == 1


def test_an_image_leaves_the_dataset_when_it_stops_being_complete(setup):
    labels, pid = setup
    labels.set_boxes(pid, IMAGES[0], [BoxInput(None, "c001", BOX)], 0, complete=True)
    assert [line["image_id"] for line in labels.box_dataset(pid)] == [IMAGES[0]]
    labels.set_boxes(pid, IMAGES[0], [BoxInput(None, "c001", BOX)], 1, complete=False)  # In progress again
    assert labels.box_dataset(pid) == []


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
