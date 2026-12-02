"""A rejection is never an example: the support is the same with and without it, whatever was rejected."""

import pytest

from continuous_learning.core.storage import write_json
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.images import ImageRecord, Images
from continuous_learning.labeling.labels import Labels
from continuous_learning.labeling.review import ReviewOp
from continuous_learning.projects.classes import Classes
from continuous_learning.projects.projects import Projects

IDS = [f"{number:016x}" for number in range(4)]


@pytest.fixture
def setup(tmp_path):
    with Workspace.open(tmp_path / "ws") as workspace:
        projects = Projects(workspace)
        project = projects.create("P")
        classes = Classes(projects)
        for name in ("A", "B", "C"):
            classes.add(project.id, name)
        records = {
            image_id: ImageRecord(image_id, f"{image_id}.jpg", (), ".jpg", "x", 1, 1, 1, "2026-01-01", "g")
            for image_id in IDS
        }
        write_json(
            projects.path_of(project.id) / "images.json",
            {"format_version": 1, "images": {key: value.to_json() for key, value in records.items()}},
        )
        yield Labels(projects, Images(projects)), project.id


def test_rejected_suggestions_never_become_examples(setup):
    labels, pid = setup
    labels.set_class(pid, IDS[0], "c001", 0)
    before = labels.support(pid)
    guess = {"score": 0.9, "level": "likely", "model": 1, "run": "j1"}
    labels.suggest_many(pid, [(image_id, {**guess, "class": "c002"}) for image_id in IDS[1:]])
    for image_id in IDS[1:]:
        labels.review(pid, image_id, 0, [ReviewOp("s1", "reject")])
    assert labels.support(pid) == before == {IDS[0]: "c001"}
    assert labels.support(pid, include_batch_accepted=True) == before
