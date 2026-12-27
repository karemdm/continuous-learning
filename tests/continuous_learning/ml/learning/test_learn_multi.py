"""Tests of ml.learning.learn_multi."""

import numpy as np
import pytest
from tests.continuous_learning.ml.learning.test_learn import DIM, Stack

from continuous_learning.core.errors_ml import NotEnoughExamples
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.groups import save_groups
from continuous_learning.labeling.classes.review import LIKELY, ReviewOp
from continuous_learning.ml.embeddings.embeddings import EmbeddingStore
from continuous_learning.ml.learning.learn_multi import class_order, level_of, reference_of
from continuous_learning.ml.measure.measure import MEASURED
from continuous_learning.ml.versions.models import HEAD_FILE, list_cards, version_dir
from continuous_learning.ml.versions.versions import read_answers

# the classes of each kind of image: Sky, Tree, both and none of them
KINDS = ((0,), (1,), (0, 1), (2,), ())


@pytest.fixture
def several(tmp_path, fake_components, make_image):
    with Workspace.open(tmp_path / "ws") as workspace:
        opened = Stack(workspace, fake_components, tmp_path / "src", make_image)
        opened.pid = opened.projects.create("Scenes", multi_label=True).id
        opened.class_ids = [opened.classes.add(opened.pid, name).id for name in ("Sky", "Tree", "Car")]
        yield opened
        opened.scheduler.shutdown()


def populate(stack, per_kind, teach, keep):
    """Give each image the sum of the centres of its classes, label ``teach`` and keep ``keep`` to measure."""
    ids = stack.add_images(per_kind * len(KINDS))
    centres = np.random.default_rng(7).normal(size=(4, DIM))
    rng = np.random.default_rng(1)
    rows, kept = [], []
    for number, image_id in enumerate(ids):
        kind, position = KINDS[number // per_kind], number % per_kind
        rows.append(centres[list(kind) or [3]].sum(axis=0) + 0.1 * rng.normal(size=DIM))
        if position < teach + keep:
            stack.labels.set_classes(stack.pid, image_id, [stack.class_ids[k] for k in kind], 0)
        if teach <= position < teach + keep:
            kept.append(image_id)
    vectors = np.asarray(rows)
    vectors = (vectors / np.linalg.norm(vectors, axis=1, keepdims=True)).astype(np.float32)
    EmbeddingStore(stack.scheduler.workspace.root, stack.extractor.fingerprint).add(ids, vectors)
    stack.labels.reserve(stack.pid, kept)
    return ids


def test_several_classes_are_learned_measured_per_class_and_suggested_as_a_set(several):
    ids = populate(several, per_kind=30, teach=8, keep=14)
    done = several.learn()
    assert done.state == "done", (done.error_code, done.error_params)
    result = done.result
    assert (result["head"], result["support"]) == ("sigmoid", 40)
    measure = result["measure"]
    assert measure["status"] == MEASURED and measure["multi_label"] and measure["n"] == 70
    assert [row["n"] for row in measure["classes"]] == [28, 28, 14]
    assert measure["micro_f1"] > 0.9 and measure["macro_f1"] > 0.9
    project_dir = several.projects.path_of(several.pid)
    card = list_cards(project_dir)[0]
    assert card["multi_label"] and card["head"]["kind"] == "sigmoid"
    assert set(card["head"]["thresholds"]) == set(several.class_ids)
    likely = card["head"]["likely"]
    assert (likely["status"], likely["source"], likely["n"]) == ("calibrated", "measure", 70)
    assert likely["likely"] >= 25 and likely["right"] == likely["likely"]
    assert card["suggested"]["likely"] > 0
    assert card["support"]["per_class"] == dict.fromkeys(several.class_ids[:2], 16) | {
        several.class_ids[2]: 8
    }
    with np.load(version_dir(project_dir, 1) / HEAD_FILE) as head:
        assert head["weights"].shape == (DIM, 3) and str(head["kind"]) == "sigmoid"
    answers = read_answers(project_dir, 1)
    both = answers[ids[2 * 30 + 29]]  # an image nobody labelled that shows Sky and Tree
    assert {item["class"] for item in both["classes"]} == set(several.class_ids[:2])
    assert answers[ids[4 * 30 + 29]]["classes"] == []  # none of these
    suggestion = several.labels.get(several.pid, ids[29]).suggestions[0]
    assert [item["class"] for item in suggestion["classes"]] == [several.class_ids[0]]


def test_the_card_counts_the_levels_label_shows_after_the_rejections(several):
    ids = populate(several, per_kind=30, teach=8, keep=14)
    assert several.learn().state == "done"
    unlabeled = [image_id for number, image_id in enumerate(ids) if number % 30 >= 8 + 14]
    records = [several.labels.get(several.pid, image_id) for image_id in unlabeled]
    likely = [record for record in records if record.suggestions and record.suggestions[0]["level"] == LIKELY]
    a_set = next(record for record in likely if record.suggestions[0]["classes"])
    none = next(record for record in likely if record.suggestions[0]["classes"] == [])
    for record in (a_set, none):
        several.labels.review(several.pid, record.image_id, record.rev, [ReviewOp("s1", "reject")])
    done = several.learn()
    assert done.state == "done", (done.error_code, done.error_params)
    card = list_cards(several.projects.path_of(several.pid))[-1]
    shown = several.labels.review_summary(several.pid)
    assert (card["suggested"]["likely"], card["suggested"]["uncertain"]) == (shown.likely, shown.uncertain)
    assert card["rejections"] == 2


def test_an_image_kept_to_measure_nearly_the_same_as_an_example_is_left_out_of_the_measure(several):
    ids = populate(several, per_kind=30, teach=8, keep=14)
    project_dir = several.projects.path_of(several.pid)
    save_groups(project_dir, several.extractor.fingerprint, 0.95, {ids[0]: "g", ids[8]: "g"})
    done = several.learn()
    assert done.state == "done", (done.error_code, done.error_params)
    measure = done.result["measure"]
    assert measure["n"] == 69 and measure["similar_to_example"] == 1


def test_too_few_examples_of_a_class_or_of_its_absence_refuse_to_learn():
    support = {"a": ("x",), "b": ("x",), "c": ("x", "y"), "d": ("y",), "e": ()}
    assert class_order(support, ["y", "x", "z"]) == ("y", "x")
    with pytest.raises(NotEnoughExamples):
        class_order({"a": ("x",), "b": ("x",), "c": ("y",)}, ["x", "y"])


def test_the_level_and_the_reference_of_an_image():
    thresholds = np.array([0.5, 0.2])
    assert level_of(np.array([0.95, 0.05]), thresholds, 0.5) == "likely"  # 0.9 and 0.75 of the room
    assert level_of(np.array([0.95, 0.15]), thresholds, 0.5) == "uncertain"  # 0.25 below a low threshold
    assert level_of(np.array([0.95, 0.05]), thresholds, None) == "uncertain"
    assert reference_of(None) is None
