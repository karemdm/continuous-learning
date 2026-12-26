"""A class that a person gave an image changes only when a person asks for that image.

Only an explicit write for the image itself (a save of the image, a selection label that holds it, a clear)
may replace a person's class. A model guess, a bulk acceptance of guesses, an import that keeps what is
there, and a write for any other image leave it, its provenance and its revision exactly as they were; and
every replacement keeps the class it replaced, with who and when, in the history of the image.
"""

import pytest

from continuous_learning.core.errors_labels import LabelProtected
from continuous_learning.core.storage import write_json
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.classes.constants import KEPT
from continuous_learning.labeling.classes.review import ReviewOp
from continuous_learning.labeling.classes.summaries import ClassImport
from continuous_learning.labeling.labels import Labels
from continuous_learning.projects.classes import Classes
from continuous_learning.projects.image_records import ImageRecord
from continuous_learning.projects.projects import Projects

MINE = "a" * 16
OTHER = "b" * 16


@pytest.fixture
def setup(tmp_path):
    with Workspace.open(tmp_path / "ws") as workspace:
        projects = Projects(workspace)
        project = projects.create("P")
        classes = Classes(projects)
        for name in ("A", "B", "C"):
            classes.add(project.id, name)
        records = {
            image: ImageRecord(image, f"{image[0]}.jpg", (), ".jpg", "x", 1, 1, 1, "2026-01-01", "g")
            for image in (MINE, OTHER)
        }
        write_json(
            projects.path_of(project.id) / "images.json",
            {"format_version": 1, "images": {key: item.to_json() for key, item in records.items()}},
        )
        yield Labels(projects, Images(projects)), project.id


def test_nothing_but_a_request_for_the_image_changes_a_persons_class(setup):
    labels, pid = setup
    mine = labels.set_class(pid, MINE, "c001", 0)
    # a model guesses another class, alone and in a batch
    labels.suggest(pid, MINE, "c003", 0.99, 1, "r1")
    guess = {"class": "c003", "score": 0.9, "level": "likely", "model": 2, "run": "r2"}
    labels.suggest_many(pid, [(MINE, guess)])
    # a bulk acceptance of guesses is refused
    with pytest.raises(LabelProtected):
        labels.set_class(pid, MINE, "c003", mine.rev, "accepted_batch")
    # an import that keeps what is there
    assert labels.import_classes(pid, [ClassImport(MINE, "c003")], False)[MINE].outcome == KEPT
    # writes for another image: alone, in a selection, accepted, cleared
    labels.set_class(pid, OTHER, "c003", 0)
    labels.bulk_set(pid, [OTHER], "c002")
    labels.clear(pid, OTHER, 2)
    after = labels.get(pid, MINE)
    assert (after.image_classes, after.rev, after.updated, after.history) == (
        mine.image_classes,
        mine.rev,
        mine.updated,
        (),
    )


@pytest.mark.parametrize("how", ["save", "selection", "clear"])
def test_a_request_for_the_image_changes_it_and_the_history_says_what_it_was(setup, how):
    labels, pid = setup
    mine = labels.set_class(pid, MINE, "c001", 0)
    if how == "save":
        labels.set_class(pid, MINE, "c002", mine.rev)
    elif how == "selection":
        labels.bulk_set(pid, [MINE], "c002")
    else:
        labels.clear(pid, MINE, mine.rev)
    (item,) = labels.get(pid, MINE).history
    assert (item["class"], item["source"], item["at"]) == ("c001", "human", mine.class_label.at)
    assert item["replaced_by"] == "human" and item["replaced_at"] >= mine.class_label.at


def test_a_review_of_the_image_is_a_request_and_its_undo_leaves_a_trace(setup):
    labels, pid = setup
    mine = labels.set_class(pid, MINE, "c001", 0)
    guess = {"class": "c002", "score": 0.9, "level": "likely", "model": 2, "run": "r2"}
    labels.suggest_many(pid, [(OTHER, guess)])
    accepted = labels.review(pid, OTHER, 0, [ReviewOp("s1", "accept")])  # a review of another image
    labels.undo_review(pid, OTHER, accepted.rev)
    after = labels.get(pid, MINE)
    assert (after.image_classes, after.rev, after.history) == (mine.image_classes, mine.rev, ())
    (item,) = labels.get(pid, OTHER).history
    assert (item["class"], item["source"], item["replaced_via"]) == ("c002", "confirmed", "undo")
    assert item["from"] == {"model": 2, "run": "r2", "level": "likely", "class": "c002"}
