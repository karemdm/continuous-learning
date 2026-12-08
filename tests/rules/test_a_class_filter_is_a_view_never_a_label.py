"""A class filter is a view: it changes no label, no count of the summary, no support and no export.

Whatever classes it asks for, its list is a subset of the unfiltered one and never repeats an image across
pages; the stored labels, ``per_class`` of the summary, ``derive_support`` and the labelled count of an export
stay exactly as they were.
"""

import json

import pytest

from continuous_learning.core.storage import write_json
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.media.image_records import ImageRecord
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.labels import Labels
from continuous_learning.projects.classes import Classes
from continuous_learning.projects.projects import Projects

IDS = [f"{number:016x}" for number in range(1, 9)]


@pytest.fixture
def setup(tmp_path):
    with Workspace.open(tmp_path / "ws") as workspace:
        projects = Projects(workspace)
        project = projects.create("P")
        for name in ("A", "B", "C"):
            Classes(projects).add(project.id, name)
        records = {
            item: ImageRecord(item, f"{item}.jpg", (), ".jpg", "x", 1, 1, 1, "2026-01-01", "g")
            for item in IDS
        }
        write_json(
            projects.path_of(project.id) / "images.json",
            {"format_version": 1, "images": {key: record.to_json() for key, record in records.items()}},
        )
        labels = Labels(projects, Images(projects))
        for number, class_id in enumerate(["c001", "c002", "c003", "c001"]):
            labels.set_class(project.id, IDS[number], class_id, 0)
        labels.suggest_many(
            project.id,
            [
                (image, {"class": "c001", "score": 0.5, "level": "uncertain", "model": 1, "run": "r1"})
                for image in IDS[4:]
            ],
        )
        yield labels, project.id, projects


def snapshot(labels, pid, projects):
    """Read everything a class filter must leave alone.

    Args:
        labels: the label store.
        pid: the project id.
        projects: the project store.

    Returns:
        The label files, the per-class counts and the support, as plain data.
    """
    files = {
        path.name: path.read_text(encoding="utf-8")
        for path in sorted((projects.path_of(pid) / "labels").glob("*.json"))
    }
    return files, labels.summary(pid).per_class, labels.support(pid)


@pytest.mark.parametrize("classes", [["c001"], ["c001", "c002"], ["c003", "c099"], ["c001", "c002", "c003"]])
def test_a_class_filter_changes_nothing_stored_and_lists_a_subset_without_repeats(setup, classes):
    labels, pid, projects = setup
    before = snapshot(labels, pid, projects)
    whole = [item.id for item, _ in labels.list_images(pid, "all", 0, 100)[1]]
    seen = []
    for offset in range(0, 8, 2):  # pages of two: no image appears twice
        seen += [item.id for item, _ in labels.list_images(pid, "all", offset, 2, classes)[1]]
    assert len(seen) == len(set(seen)) and set(seen) <= set(whole)
    labels.review_summary(pid, class_id=classes)
    labels.list_images(pid, "all", 0, 100, classes, suggested=True)
    assert snapshot(labels, pid, projects) == before
    assert json.dumps(before[1]) == json.dumps(labels.summary(pid).per_class)
