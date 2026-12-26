"""A suggestion of a model is never a label: it never counts as labelled, as progress or as support.

Whatever a model guesses, the summary, the counts of the review, the label state of the index and the support
of a training count only what a person decided. An image with a guess is "to review" until a person labels it;
an image kept to measure is held back from the review, so the measure stays blind.
"""

import pytest

from continuous_learning.core.storage import write_json
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.classes.filters import derive_support
from continuous_learning.labeling.classes.summaries import ClassImport, is_labeled
from continuous_learning.labeling.labels import Labels
from continuous_learning.projects.classes import Classes
from continuous_learning.projects.image_records import ImageRecord
from continuous_learning.projects.projects import Projects

IMAGES = ["a" * 16, "b" * 16, "c" * 16, "d" * 16]
LEVELS = ("likely", "uncertain", "dont_know", "likely")


@pytest.fixture
def setup(tmp_path):
    with Workspace.open(tmp_path / "ws") as workspace:
        projects = Projects(workspace)
        project = projects.create("P")
        classes = Classes(projects)
        classes.add(project.id, "A")
        classes.add(project.id, "B")
        records = {
            item: ImageRecord(item, f"{item}.jpg", (), ".jpg", "x", 1, 1, 1, "2026-01-01", "g")
            for item in IMAGES
        }
        write_json(
            projects.path_of(project.id) / "images.json",
            {"format_version": 1, "images": {key: record.to_json() for key, record in records.items()}},
        )
        yield Labels(projects, Images(projects)), project.id


def test_guesses_never_count_as_labels_progress_or_support(setup):
    labels, pid = setup
    labels.import_references(pid, [ClassImport(IMAGES[3], "c001")], "measure_some")
    guesses = [
        (image, {"class": "c001", "score": 0.99, "level": level, "model": 1, "run": "r1"})
        for image, level in zip(IMAGES, LEVELS, strict=True)
    ]
    labels.suggest_many(pid, guesses)
    summary = labels.summary(pid)
    counts = labels.review_summary(pid)
    entries = [labels.get(pid, image).entry() for image in IMAGES]
    assert summary.labeled == 0 and summary.per_class == {"c001": 0, "c002": 0}
    assert (counts.labeled, counts.to_review, counts.held_back) == (0, 3, 1)
    assert not any(is_labeled(entry) for entry in entries)
    assert derive_support(entries, include_batch_accepted=True) == {}
    assert labels.support(pid) == {}


def test_the_three_buckets_always_add_up_to_the_images(setup):
    labels, pid = setup
    labels.suggest_many(
        pid, [(IMAGES[0], {"class": "c002", "score": 0.5, "level": "uncertain", "model": 1, "run": "r1"})]
    )
    labels.set_class(pid, IMAGES[1], "c001", 0)
    for include in (False, True):
        counts = labels.review_summary(pid, include_reference=include)
        assert counts.to_label + counts.to_review + counts.labeled == counts.total == len(IMAGES)
