"""An image kept to measure never reveals its level through any query, even with ``include_reference``.

The list item carries no level (see the rule of the suggestion), and neither does a filter, a sort or a
count: the held image matches no ``level`` filter, goes after every level in the review order and is in no
per-level count. So whatever level the model guessed for it, every query answers the same, and a person
cannot infer the level before "Show suggestion" on that one image. The one-image route of the label
(``GET .../labels/{image_id}``) gives no suggestion for it either, for classification and for boxes, and the
suggestion route gives no score for it even when the person asks to see its suggestion.
"""

import pytest
from tests.conftest import answer_of

from continuous_learning.core.storage import write_json
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.boxes.boxes import BoxInput
from continuous_learning.labeling.classes.summaries import ClassImport, ObjectImport
from continuous_learning.labeling.labels import Labels
from continuous_learning.projects.classes import Classes
from continuous_learning.projects.image_records import ImageRecord
from continuous_learning.projects.projects import Projects
from continuous_learning.web.api.labels.labels_api import get_type_label
from continuous_learning.web.api.labels.outlines_api import image_outlines
from continuous_learning.web.api.labels.suggestions_api import get_suggestion

LEVELS = ("likely", "uncertain", "dont_know")
HELD = "a" * 16
OTHERS = {"likely": "b" * 16, "uncertain": "c" * 16, "dont_know": "d" * 16}


def build(root, held_level):
    """Make a project whose image kept to measure got a guess of ``held_level``, and the other images theirs.

    Args:
        root: an empty folder for the workspace.
        held_level: the level the model guessed for the image kept to measure.

    Returns:
        The label store and the project id.
    """
    workspace = Workspace.open(root)
    projects = Projects(workspace)
    project = projects.create("P")
    Classes(projects).add(project.id, "A")
    Classes(projects).add(project.id, "B")
    ids = [HELD, *OTHERS.values()]
    records = {
        item: ImageRecord(item, f"{item}.jpg", (), ".jpg", "x", 1, 1, 1, "2026-01-01", "g") for item in ids
    }
    write_json(
        projects.path_of(project.id) / "images.json",
        {"format_version": 1, "images": {key: record.to_json() for key, record in records.items()}},
    )
    labels = Labels(projects, Images(projects))
    labels.import_references(project.id, [ClassImport(HELD, "c001")], "measure_some")
    guesses = [(HELD, held_level), *((image, level) for level, image in OTHERS.items())]
    labels.suggest_many(
        project.id,
        [
            (image, {"class": "c002", "score": 0.9, "level": level, "model": 1, "run": "r1"})
            for image, level in guesses
        ],
    )
    return labels, project.id, workspace


def queries(labels, pid):
    """Run every query path with ``include_reference`` and give its answer.

    Args:
        labels: the label store.
        pid: the project id.

    Returns:
        A dict of the query name to what it answered: ids for a list, the counts for a summary.
    """
    answers = {}
    for level in LEVELS:
        _, page = labels.list_images(pid, "all", 0, 50, level=level, include_reference=True)
        answers[f"level={level}"] = [record.id for record, _ in page]
    _, page = labels.list_images(pid, "all", 0, 50, level=LEVELS, include_reference=True)
    answers["level=all"] = [record.id for record, _ in page]
    _, page = labels.list_images(pid, "all", 0, 50, suggested=True, review_order=True, include_reference=True)
    answers["sort=review"] = [record.id for record, _ in page]
    _, page = labels.list_images(pid, "all", 0, 50, suggested=True, include_reference=True)
    answers["suggested"] = [record.id for record, _ in page]
    counts = labels.review_summary(pid, include_reference=True)
    answers["summary"] = (counts.likely, counts.uncertain, counts.dont_know)
    return answers


def test_no_level_filter_matches_an_image_kept_to_measure(tmp_path):
    labels, pid, workspace = build(tmp_path / "ws", "likely")
    with workspace:
        answers = queries(labels, pid)
    for level in LEVELS:
        assert answers[f"level={level}"] == [OTHERS[level]]
    assert answers["level=all"] == list(OTHERS.values())
    assert HELD in answers["suggested"]  # it is listed for review, with no level to tell


def test_the_review_order_puts_it_after_every_level(tmp_path):
    labels, pid, workspace = build(tmp_path / "ws", "dont_know")
    with workspace:
        order = queries(labels, pid)["sort=review"]
    assert order == [OTHERS["uncertain"], OTHERS["dont_know"], OTHERS["likely"], HELD]


def test_the_level_counts_never_include_it(tmp_path):
    labels, pid, workspace = build(tmp_path / "ws", "uncertain")
    with workspace:
        assert queries(labels, pid)["summary"] == (1, 1, 1)


@pytest.mark.parametrize("held_level", LEVELS)
def test_every_query_answers_the_same_whatever_level_the_model_guessed(tmp_path, held_level):
    reference_labels, reference_pid, reference_workspace = build(tmp_path / "base", "likely")
    with reference_workspace:
        expected = queries(reference_labels, reference_pid)
    labels, pid, workspace = build(tmp_path / "other", held_level)
    with workspace:
        assert queries(labels, pid) == expected


def box_project(root):
    """Make a box project with one image kept to measure and one plain image, both with a box suggestion.

    Args:
        root: an empty folder for the workspace.

    Returns:
        The label store, the project id and the workspace.
    """
    workspace = Workspace.open(root)
    projects = Projects(workspace)
    project = projects.create("P", types=["detection"])
    Classes(projects).add(project.id, "A", annotation_type="detection")
    records = {
        item: ImageRecord(item, f"{item}.jpg", (), ".jpg", "x", 10, 10, 10, "2026-01-01", "g")
        for item in (HELD, OTHERS["likely"])
    }
    write_json(
        projects.path_of(project.id) / "images.json",
        {"format_version": 1, "images": {key: record.to_json() for key, record in records.items()}},
    )
    labels = Labels(projects, Images(projects))
    box = {"class": "c001", "bbox": [0.1, 0.1, 0.5, 0.5], "score": 0.9, "level": "likely"}
    answer_of(
        labels.import_box_reference_batch(
            project.id,
            [ObjectImport(HELD, (BoxInput(None, "c001", (0.2, 0.2, 0.4, 0.4)),), False)],
            "measure_some",
        )
    )
    labels.suggest_boxes_many(
        project.id, [(image, {"boxes": [box], "model": 1, "run": "r1"}) for image in (HELD, OTHERS["likely"])]
    )
    return labels, project.id, workspace


def test_the_label_route_gives_no_classification_suggestion_for_an_image_kept_to_measure(tmp_path):
    labels, pid, workspace = build(tmp_path / "ws", "likely")
    with workspace:
        held = get_type_label(pid, "classification", HELD, labels)
        plain = get_type_label(pid, "classification", OTHERS["likely"], labels)
        assert held.suggestions == [] and held.has_reference
        assert [item["level"] for item in plain.suggestions] == ["likely"]


def test_the_label_route_gives_no_box_suggestion_for_an_image_kept_to_measure(tmp_path):
    labels, pid, workspace = box_project(tmp_path / "ws")
    with workspace:
        held = get_type_label(pid, "detection", HELD, labels)
        plain = get_type_label(pid, "detection", OTHERS["likely"], labels)
        assert held.suggestions == [] and held.has_reference
        assert [item["kind"] for item in plain.suggestions] == ["box"]


def test_the_suggestion_route_never_gives_a_score_of_an_image_kept_to_measure(tmp_path):
    labels, pid, workspace = build(tmp_path / "ws", "likely")
    with workspace:
        held = get_suggestion(pid, "classification", HELD, labels.images, labels, include_reference=True)
    assert held.has_suggestion and held.level == "likely"
    assert held.score is None and held.threshold is None and all(item.score is None for item in held.top)


def test_the_boxes_of_an_image_kept_to_measure_never_give_their_score(tmp_path):
    labels, pid, workspace = box_project(tmp_path / "ws")
    with workspace:
        held = get_suggestion(pid, "detection", HELD, labels.images, labels, include_reference=True)
        plain = get_suggestion(pid, "detection", OTHERS["likely"], labels.images, labels)
        folder = labels.projects.path_of(pid)
        both = (HELD, OTHERS["likely"])
        outlines = {image: image_outlines(labels, pid, "detection", folder, image) for image in both}
    assert [item.score for item in held.boxes] == [None] and [item.score for item in plain.boxes] == [0.9]
    assert outlines[HELD][1:] == ([], 0)  # no outline, level or count of a guess on a thumbnail either
    assert [item.score for item in outlines[OTHERS["likely"]][1]] == [0.9]
