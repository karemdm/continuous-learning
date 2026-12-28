"""Tests of ml.learning.memory_predict."""

from functools import partial

import numpy as np
import pytest
from tests.continuous_learning.ml.learning.conftest import CLASS_NAMES, DIM, FAST, WAIT, Stack, populate

from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.workspace import Workspace
from continuous_learning.ml.embeddings.embeddings import EmbeddingStore
from continuous_learning.ml.embeddings.heads import head_arrays
from continuous_learning.ml.learning.finetune import RESUME_PREDICT, submit_predict
from continuous_learning.ml.learning.memory_predict import model_from_head
from continuous_learning.ml.versions.models import HEAD_FILE, list_cards, version_dir
from continuous_learning.ml.versions.versions import read_answers, write_current


@pytest.fixture
def kit(tmp_path, fake_components, make_image):
    with Workspace.open(tmp_path / "ws") as workspace:
        opened = Stack(workspace, fake_components, tmp_path / "src", make_image)
        yield opened
        opened.scheduler.shutdown()


def predict(kit):
    job = submit_predict(
        kit.scheduler, kit.images, kit.labels, None, kit.components, kit.devices, kit.pid, limits=FAST
    )
    return kit.scheduler.wait(job.id, WAIT)


def test_the_stored_head_answers_as_the_version_did(kit):
    kit.populate(per_class=12, teach=4, references=2)
    kit.learn()
    project = kit.images.projects.path_of(kit.pid)
    with np.load(version_dir(project, 1) / HEAD_FILE, allow_pickle=False) as arrays:
        model = model_from_head(arrays)
    assert head_arrays(model).keys() == set(arrays.files)
    rng = np.random.default_rng(3)
    queries = rng.normal(size=(5, model.support.shape[1])).astype(np.float32)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)
    assert model.predict(queries).level  # it answers new vectors


def test_images_added_after_a_version_of_examples_get_its_suggestions_without_a_new_version(kit):
    kit.populate(per_class=12, teach=4, references=2)
    assert kit.learn().result["model"] == 1
    project = kit.images.projects.path_of(kit.pid)
    write_current(project, "classification", 1)
    before = read_answers(project, 1)
    added = kit.add_images(6)
    kinds = np.repeat(np.arange(len(CLASS_NAMES)), 2)
    kit.embed_with_structure(added, kinds, seed=7)
    done = predict(kit)
    assert done.state == "done" and done.result["predicted"] == 6 and done.result["suggested"] == 6
    assert [card["number"] for card in list_cards(project)] == [1]  # no copy version
    answers = read_answers(project, 1)
    assert answers.items() >= before.items() and set(answers) - set(before) == set(added)
    for image_id, kind in zip(added, kinds, strict=True):
        suggestion = kit.labels.get(kit.pid, image_id).suggestions[0]
        assert (suggestion["model"], suggestion["class"]) == (1, kit.class_ids[int(kind)])
        assert suggestion["near"] and all(near["image"] for near in suggestion["near"])
    assert predict(kit).result["predicted"] == 0  # answered already: nothing to do again


def test_a_version_of_several_classes_per_image_suggests_a_set_of_classes_for_new_images(several):  # noqa: F811
    populate(several, per_kind=30, teach=8, keep=14)
    assert several.learn().result["model"] == 1
    project = several.images.projects.path_of(several.pid)
    write_current(project, "classification", 1)
    both, neither = several.add_images(2)
    centres = np.random.default_rng(7).normal(size=(4, DIM))  # the centres of populate: Sky, Tree, Car, none
    rows = np.stack([centres[0] + centres[1], centres[3]])
    vectors = (rows / np.linalg.norm(rows, axis=1, keepdims=True)).astype(np.float32)
    store = EmbeddingStore(several.scheduler.workspace.root, several.extractor.fingerprint)
    store.add([both, neither], vectors)
    done = predict(several)
    assert done.state == "done", (done.error_code, done.error_params)
    result = done.result
    assert result["predicted"] == result["suggested"] == sum(result["levels"].values()) >= 2
    answers = read_answers(project, 1)
    assert {item["class"] for item in answers[both]["classes"]} == set(several.class_ids[:2])
    assert answers[neither]["classes"] == []  # none of these
    suggestion = several.labels.get(several.pid, both).suggestions[0]
    assert (suggestion["model"], len(suggestion["classes"])) == (1, 2)


def test_the_reading_of_new_images_for_a_suggestion_is_a_step_of_the_suggestion(kit):
    kit.populate(per_class=12, teach=4, references=2)
    assert kit.learn().result["model"] == 1
    write_current(kit.images.projects.path_of(kit.pid), "classification", 1)
    kit.add_images(3)
    job = submit_predict(
        kit.scheduler, kit.images, kit.labels, None, kit.components, kit.devices, kit.pid, limits=FAST
    )
    kit.scheduler.wait(job.id, WAIT)
    assert (job.kind, job.params["step_of"]) == ("ml_embed", "ml_predict")


def test_two_predictions_asked_at_once_queue_one_embedding_then_one_prediction(kit, at_once):
    kit.populate(per_class=12, teach=4, references=2)
    assert kit.learn().result["model"] == 1
    write_current(kit.images.projects.path_of(kit.pid), "classification", 1)
    kit.add_images(3)
    ask = partial(
        submit_predict, kit.scheduler, kit.images, kit.labels, None, kit.components, kit.devices, kit.pid
    )
    with kit.scheduler.hold():
        embeds = at_once(kit.scheduler, partial(ask, limits=FAST))
    assert len(embeds) == 2 and embeds[0].id == embeds[1].id and embeds[0].kind == "ml_embed"
    embedded = kit.scheduler.wait(embeds[0].id, WAIT)
    kit.scheduler.wait(embedded.result["next_job"], WAIT)
    with kit.scheduler.hold():
        predicts = at_once(kit.scheduler, ask)
    assert len(predicts) == 2 and predicts[0].id == predicts[1].id and predicts[0].kind == "ml_predict"
    kit.scheduler.wait(predicts[0].id, WAIT)


def test_a_prediction_stopped_while_its_images_wait_for_an_embedding_goes_on_after_a_restart(kit):
    kit.populate(per_class=12, teach=4, references=2)
    assert kit.learn().result["model"] == 1
    write_current(kit.images.projects.path_of(kit.pid), "classification", 1)
    kit.add_images(3)
    with kit.scheduler.hold():
        job = submit_predict(
            kit.scheduler, kit.images, kit.labels, None, kit.components, kit.devices, kit.pid, limits=FAST
        )
        kit.scheduler.request_stop()
    assert job.kind == "ml_embed"
    kit.scheduler.shutdown()
    kit.scheduler = Scheduler(kit.scheduler.workspace)
    kit.scheduler.remakes.add(
        RESUME_PREDICT,
        partial(submit_predict, kit.scheduler, kit.images, kit.labels, None, kit.components, kit.devices),
    )
    kit.scheduler.start()
    embedded = kit.scheduler.wait(job.id, WAIT)
    assert embedded.state == "done", (embedded.error_code, embedded.error_params)
    done = kit.scheduler.wait(embedded.result["next_job"], WAIT)
    assert done.state == "done" and done.result["predicted"] == 3, (done.error_code, done.error_params)
