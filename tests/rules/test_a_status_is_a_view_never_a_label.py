"""The state of an image of boxes (To label, In progress, Complete, No object) is a view, never a label.

Listing or counting by state changes no stored label and no support; the images the export counts as labelled
are exactly In progress + Complete + No object; and each image is in exactly one state, so the four states and
the suggestions to review add up to the images of the scope, with or without a class filter.
"""

import pytest

from continuous_learning.core.storage import write_json
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.boxes.boxes import BoxInput
from continuous_learning.labeling.boxes.status import STATUSES
from continuous_learning.labeling.labels import Labels
from continuous_learning.projects.classes import Classes
from continuous_learning.projects.image_records import ImageRecord
from continuous_learning.projects.projects import Projects

IDS = [f"{number:016x}" for number in range(1, 9)]
FULL = [0.0, 0.0, 0.5, 0.5]


@pytest.fixture
def setup(tmp_path):
    with Workspace.open(tmp_path / "ws") as workspace:
        projects = Projects(workspace)
        project = projects.create("P", types=["detection"])
        Classes(projects).add(project.id, "A", annotation_type="detection")
        Classes(projects).add(project.id, "B", annotation_type="detection")
        records = {
            item: ImageRecord(item, f"{item}.jpg", (), ".jpg", "x", 10, 4, 3, "2026-01-01", "g")
            for item in IDS
        }
        write_json(
            projects.path_of(project.id) / "images.json",
            {"format_version": 1, "images": {key: record.to_json() for key, record in records.items()}},
        )
        labels = Labels(projects, Images(projects))
        pid = project.id
        box = BoxInput(None, "c001", FULL, "human")
        labels.set_boxes(pid, IDS[0], [box], 0, complete=True)
        labels.set_boxes(pid, IDS[1], [], 0, complete=True)
        labels.set_boxes(pid, IDS[2], [box], 0)
        labels.set_boxes(pid, IDS[3], [], 0, absent=["c002"])
        yield labels, pid, projects


def test_listing_and_counting_by_state_change_nothing_stored(setup):
    labels, pid, projects = setup
    folder = projects.path_of(pid) / "labels"
    before = {path.name: path.read_text(encoding="utf-8") for path in sorted(folder.glob("*.json"))}
    support = labels.support(pid, annotation_type="detection")
    for state in STATUSES:
        labels.list_images(pid, "all", 0, 100, annotation_type="detection", status=[state])
    labels.status_summary(pid, annotation_type="detection", class_id="c001")
    after = {path.name: path.read_text(encoding="utf-8") for path in sorted(folder.glob("*.json"))}
    assert after == before and labels.support(pid, annotation_type="detection") == support


def test_the_labelled_images_are_in_progress_complete_and_no_object_and_each_image_is_in_one_state(setup):
    labels, pid, _ = setup
    counts = labels.status_summary(pid, annotation_type="detection")
    assert (counts.to_label, counts.in_progress, counts.complete, counts.no_object) == (4, 2, 1, 1)
    assert counts.in_progress + counts.complete + counts.no_object == labels.count_labeled(pid, "detection")
    # an image in progress (a box, or only a class marked absent) is not labeled on any screen
    shown = labels.summary(pid, annotation_type="detection").labeled
    assert labels.type_facts(pid, "detection").labeled == shown == counts.complete + counts.no_object
    listed = [
        labels.list_images(pid, "all", 0, 100, annotation_type="detection", status=[state])[1]
        for state in STATUSES
    ]
    ids = [item.id for page in listed for item, _ in page]
    assert sorted(ids) == sorted(IDS) and len(ids) == len(set(ids))
    for scope in (IDS[:3], IDS[3:], []):
        part = labels.status_summary(pid, annotation_type="detection", only=scope)
        assert part.to_label + part.in_progress + part.complete + part.no_object == len(scope)
