import json

import pytest
from tests.conftest import answer_of

from continuous_learning.core.workspace import Workspace
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.boxes.boxes import BoxInput
from continuous_learning.labeling.classes.constants import ACCEPTED_BATCH, HUMAN
from continuous_learning.labeling.classes.summaries import ObjectImport
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.detection.box_data import (
    NO_CLASS,
    VIEW_FILE,
    BoxSupport,
    main_class,
    trainable_boxes,
    view_lines,
    write_view,
)
from continuous_learning.projects.classes import Classes
from continuous_learning.projects.image_records import Candidate
from continuous_learning.projects.projects import Projects


def line(image_id, classes, complete=False, absent=()):
    objects = [{"kind": "box", "class": name, "bbox": [0.1, 0.1, 0.2, 0.2]} for name in classes]
    return {"image_id": image_id, "objects": objects, "absent": list(absent), "complete": complete}


def test_classes_with_too_few_boxes_are_left_out_with_their_complete_mark():
    view = [
        line("a", ["c1", "c1", "c2"], complete=True),
        line("b", ["c1"], complete=True),
        line("c", ["c2"], absent=["c3"]),
        line("d", [], absent=["c2"]),
    ]
    support = trainable_boxes(view, 3)
    assert support.classes == ["c1"]
    assert support.left_out == {"c2": 2}
    by_id = {item["image_id"]: item for item in support.lines}
    assert by_id["a"]["complete"] is False  # its c2 box left the view: the rest is not all background
    assert [item["class"] for item in by_id["a"]["objects"]] == ["c1", "c1"]
    assert by_id["b"]["complete"] is True
    assert by_id["c"] == {"image_id": "c", "objects": [], "absent": ["c3"], "complete": False}
    assert "d" not in by_id  # nothing is known about it any more: never a negative
    assert support.counts() == {"classes": 1, "support_images": 3, "instances": 3, "per_class": {"c1": 3}}


def test_every_class_is_kept_with_a_minimum_of_one():
    support = trainable_boxes([line("a", ["c2", "c1"], complete=True)], 1)
    assert support == BoxSupport(support.lines, ["c1", "c2"], {})
    assert support.lines[0]["complete"] is True


def test_the_main_class_is_the_most_frequent_then_the_smallest_id():
    assert main_class(line("a", ["c2", "c1", "c2"])) == "c2"
    assert main_class(line("a", ["c3", "c1"])) == "c1"
    assert main_class(line("a", [], complete=True)) == NO_CLASS


@pytest.fixture
def store(tmp_path, make_image):
    with Workspace.open(tmp_path / "ws") as workspace:
        projects = Projects(workspace)
        images = Images(projects)
        labels = Labels(projects, images)
        project = projects.create("Boxes", types=["detection"])
        Classes(projects, labels.count_class).add(project.id, "Scratch", annotation_type="detection")
        paths = [make_image(tmp_path / "src" / f"{n}.jpg", seed=n, size=(40, 20)) for n in range(3)]
        images.ingest(
            project.id, [Candidate(path, path.name, "src") for path in paths], lambda *_: None, lambda: False
        )
        ids = {record.name: image_id for image_id, record in images.load(project.id).items()}
        yield images, labels, project.id, [ids[f"{n}.jpg"] for n in range(3)]


def test_the_view_adds_path_size_and_group_and_never_reads_a_reference(store, tmp_path):
    images, labels, pid, ids = store
    labels.set_boxes(pid, ids[0], [BoxInput(None, "c001", [0.1, 0.1, 0.5, 0.5], HUMAN)], 0, complete=True)
    labels.set_boxes(
        pid, ids[1], [BoxInput(None, "c001", [0.2, 0.2, 0.3, 0.3], ACCEPTED_BATCH)], 0, complete=True
    )
    answer_of(
        labels.import_box_reference_batch(
            pid,
            [ObjectImport(ids[2], (BoxInput(None, "c001", [0.1, 0.1, 0.4, 0.4], HUMAN),), False)],
            "measure_all",
        )
    )
    view = labels.box_dataset(pid)
    lines = view_lines(images, pid, [*view, line("ffffffffffffffff", ["c001"])], {ids[0]: "g1"})
    assert len(lines) == 1  # the bulk-accepted image, the reference and an unknown id are not there
    first = lines[0]
    assert first["image_id"] == ids[0] and first["group"] == "g1"
    assert (first["w"], first["h"]) == (40, 20)
    assert first["complete"] is True and first["objects"][0]["class"] == "c001"
    assert first["path"].endswith(".jpg")
    opted = view_lines(images, pid, labels.box_dataset(pid, include_batch_accepted=True), {})
    assert [item["group"] for item in opted] == [ids[0], ids[1]]  # no group: the image is its own
    target = tmp_path / "run" / VIEW_FILE
    write_view(target, opted)
    read = [json.loads(text) for text in target.read_text(encoding="utf-8").splitlines()]
    assert read == opted
