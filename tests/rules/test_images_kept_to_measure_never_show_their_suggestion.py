"""An image kept to measure never shows what the model guessed for it in a list, so the measure stays blind.

Whatever the list asks (``include_reference`` included), the list item of such an image carries no class and
no level of the suggestion: at most an empty ``suggestion`` that says there is one. The class and the level
come only from the one-image route a person calls on purpose ("Show suggestion"). An image whose reference a
person has seen (it left the measure) shows its suggestion as any other.
"""

import pytest

from continuous_learning.core.storage import write_json
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.classes.summaries import ClassImport
from continuous_learning.labeling.labels import Labels
from continuous_learning.projects.classes import Classes
from continuous_learning.projects.image_records import ImageRecord
from continuous_learning.projects.projects import Projects
from continuous_learning.web.api.images.images_views import image_out

HELD, PLAIN = "a" * 16, "b" * 16


@pytest.fixture
def setup(tmp_path):
    with Workspace.open(tmp_path / "ws") as workspace:
        projects = Projects(workspace)
        project = projects.create("P")
        Classes(projects).add(project.id, "A")
        Classes(projects).add(project.id, "B")
        records = {
            item: ImageRecord(item, f"{item}.jpg", (), ".jpg", "x", 1, 1, 1, "2026-01-01", "g")
            for item in (HELD, PLAIN)
        }
        write_json(
            projects.path_of(project.id) / "images.json",
            {"format_version": 1, "images": {key: record.to_json() for key, record in records.items()}},
        )
        labels = Labels(projects, Images(projects))
        labels.import_references(project.id, [ClassImport(HELD, "c001")], "measure_some")
        labels.suggest_many(
            project.id,
            [
                (image, {"class": "c002", "score": 0.9, "level": "likely", "model": 1, "run": "r1"})
                for image in (HELD, PLAIN)
            ],
        )
        yield labels, project.id, records


@pytest.mark.parametrize("include_reference", [False, True])
def test_a_list_item_of_an_image_kept_to_measure_has_no_class_and_no_level(setup, include_reference):
    labels, pid, records = setup
    entry = labels.get(pid, HELD).entry()
    item = image_out(records[HELD], entry, include_reference=include_reference).model_dump()
    if include_reference:
        assert item["suggestion"] == {"class_id": None, "level": None, "rejected": []}
    else:
        assert item["suggestion"] is None
    assert "c002" not in str(item) and "likely" not in str(item)


def test_an_image_that_is_not_kept_to_measure_shows_its_suggestion(setup):
    labels, pid, records = setup
    item = image_out(records[PLAIN], labels.get(pid, PLAIN).entry()).model_dump()
    assert item["suggestion"] == {"class_id": "c002", "level": "likely", "rejected": []}
