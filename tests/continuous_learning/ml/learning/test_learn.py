import sys
import threading
from collections import Counter
from functools import partial
from pathlib import Path

import numpy as np
import pytest

from continuous_learning.core.errors_ml import (
    NotEnoughExamples,
    NothingNew,
    WeightsConsentRequired,
)
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.groups import save_groups
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.classes.constants import CONFIRMED
from continuous_learning.labeling.classes.review import LEVELS, review_counts
from continuous_learning.labeling.classes.summaries import ClassImport
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.catalog.components import Components
from continuous_learning.ml.core.runner import Limits
from continuous_learning.ml.embeddings.embed import choose_extractor
from continuous_learning.ml.embeddings.embeddings import EmbeddingStore
from continuous_learning.ml.embeddings.head_fit import fit
from continuous_learning.ml.embeddings.heads import HEADS
from continuous_learning.ml.embeddings.ranking import REASONS
from continuous_learning.ml.envs.devices import DeviceProbe, best_device
from continuous_learning.ml.learning import learn as learn_module
from continuous_learning.ml.learning.learn import FAMILY_ID, LEARN, submit_learn
from continuous_learning.ml.learning.learn_answers import reference_rows, support_fingerprint
from continuous_learning.ml.learning.memory_family import MemoryFamily
from continuous_learning.ml.learning.state import learn_state
from continuous_learning.ml.measure.measure import MEASURED, NOT_ENOUGH_DATA
from continuous_learning.ml.versions.models import HEAD_FILE, card_path, list_cards, read_check, version_dir
from continuous_learning.ml.versions.versions import list_runs, read_answers, read_order, write_current
from continuous_learning.projects.classes import Classes
from continuous_learning.projects.image_records import Candidate
from continuous_learning.projects.projects import Projects

WAIT = 60
FAST = Limits(heartbeat=20.0, cancel_grace=5.0, exit_grace=5.0, poll=0.02)
DIM = 48
CLASS_NAMES = ("Rose", "Tulip", "Daisy")


class Stack:
    """A workspace with a project of three classes whose images already have embeddings with structure."""

    def __init__(self, workspace, components, folder, make_image):
        self.projects = Projects(workspace)
        self.images = Images(self.projects)
        self.labels = Labels(self.projects, self.images)
        self.images.add_removal_listener(self.labels.discard)
        self.classes = Classes(self.projects, self.labels.count_class)
        self.scheduler = Scheduler(workspace)
        self.scheduler.start()
        self.components = components
        self.devices = DeviceProbe(Path(sys.executable), [])
        self.folder = folder
        self.make_image = make_image
        self.pid = self.projects.create("Flowers").id
        self.class_ids = [self.classes.add(self.pid, name).id for name in CLASS_NAMES]
        self.next_seed = 0

    def add_images(self, count):
        paths = []
        for _ in range(count):
            self.next_seed += 1
            paths.append(
                self.make_image(self.folder / f"{self.next_seed}.jpg", seed=self.next_seed, size=(60, 40))
            )
        before = set(self.images.load(self.pid))
        self.images.ingest(
            self.pid, [Candidate(path, path.name, "src") for path in paths], lambda *_: None, lambda: False
        )
        return [image for image in self.images.load(self.pid) if image not in before]

    @property
    def extractor(self):
        return choose_extractor(self.components.get("fakenet"), None, "cpu")

    def embed_with_structure(self, ids, kinds, noise=0.12, seed=0):
        """Give each image the embedding of its class (``kinds`` holds an index in ``CLASS_NAMES``)."""
        rng = np.random.default_rng(seed)
        centres = np.random.default_rng(99).normal(size=(len(CLASS_NAMES), DIM))
        rows = centres[kinds] + noise * rng.normal(size=(len(ids), DIM))
        rows = (rows / np.linalg.norm(rows, axis=1, keepdims=True)).astype(np.float32)
        EmbeddingStore(self.scheduler.workspace.root, self.extractor.fingerprint).add(ids, rows)

    def populate(self, per_class, teach, references):
        """Make ``per_class`` images per class: ``teach`` get a human label, ``references`` a reference."""
        ids = self.add_images(per_class * len(CLASS_NAMES))
        kinds = np.repeat(np.arange(len(CLASS_NAMES)), per_class)
        self.embed_with_structure(ids, kinds)
        truth = {}
        for number, image_id in enumerate(ids):
            kind, position = int(kinds[number]), number % per_class
            truth[image_id] = self.class_ids[kind]
            if position < teach:
                self.labels.set_class(self.pid, image_id, self.class_ids[kind], 0)
            elif position < teach + references:
                self.labels.import_references(
                    self.pid, [ClassImport(image_id, self.class_ids[kind])], "measure_some"
                )
        return ids, truth

    def learn(self, **options):
        job = submit_learn(
            self.scheduler,
            self.images,
            self.labels,
            self.components,
            self.devices,
            self.pid,
            component_id="fakenet",
            limits=FAST,
            **options,
        )
        return self.scheduler.wait(job.id, WAIT)


@pytest.fixture
def stack(tmp_path, fake_components, make_image):
    with Workspace.open(tmp_path / "ws") as workspace:
        opened = Stack(workspace, fake_components, tmp_path / "src", make_image)
        yield opened
        opened.scheduler.shutdown()


def test_learn_and_suggest_end_to_end_on_the_light_lane(stack):
    ids, truth = stack.populate(per_class=36, teach=4, references=32)
    done = stack.learn()
    assert done.state == "done", (done.error_code, done.error_params)
    assert (done.kind, done.lane, done.device) == (LEARN, "light", None)
    result = done.result
    assert (result["model"], result["support"], result["suggested"]) == (1, 12, 96)
    assert result["head"] in HEADS and set(result["levels"]) == set(LEVELS)
    assert sum(result["levels"].values()) == 0  # all 96 are kept to measure: none is a suggestion to review
    measure = result["measure"]
    assert measure["status"] == MEASURED and measure["n"] == 96
    assert measure["accuracy"]["value"] > 0.9 and measure["accuracy"]["low"] <= measure["accuracy"]["value"]
    assert [item["n"] for item in measure["classes"]] == [32, 32, 32]
    card = list_cards(stack.images.projects.path_of(stack.pid))[0]
    assert card["family"] == FAMILY_ID and card["type"] == "classification" and card["measure"] == measure
    assert result["family"] == FAMILY_ID
    assert card["support"]["per_class"] == {class_id: 4 for class_id in stack.class_ids}
    assert card["head"]["head"] == result["head"] and card["extractor"]["component"] == "fakenet"
    assert card["approach"] == "memory" and card["artefact"]["files"] == [HEAD_FILE]
    folder = version_dir(stack.images.projects.path_of(stack.pid), 1)
    assert len(read_check(stack.images.projects.path_of(stack.pid), 1)) == 96  # kept to measure
    with np.load(folder / HEAD_FILE) as kept:  # the head the export fuses with the backbone
        assert kept["support"].shape == (12, DIM) and str(kept["head"]) == result["head"]
        assert list(kept["classes"]) == sorted(stack.class_ids)


def test_the_card_counts_only_the_suggestions_a_person_can_review(stack):
    # "Suggestions made" counted the images kept to measure, which Overview and Label never show
    ids, _ = stack.populate(per_class=12, teach=4, references=4)
    done = stack.learn()
    assert done.state == "done", (done.error_code, done.error_params)
    card = list_cards(stack.images.projects.path_of(stack.pid))[0]
    shown = 4 * len(stack.class_ids)  # the images nobody labelled and that are not kept to measure
    assert card["suggested"]["n"] == shown
    assert sum(card["suggested"][level] for level in LEVELS) == shown
    assert sum(done.result["levels"].values()) == shown
    _, page = stack.labels.list_images(stack.pid, "all", 0, 1000, annotation_type="classification")
    counts = review_counts(entry for _, entry in page)  # what Overview and Label say
    assert counts.to_review == shown and counts.held_back == shown
    assert counts.likely + counts.uncertain + counts.dont_know == shown


def test_suggestions_never_touch_a_label_and_a_guess_is_never_support(stack):
    ids, truth = stack.populate(per_class=12, teach=4, references=6)
    before = {image_id: stack.labels.get(stack.pid, image_id) for image_id in ids}
    stack.learn()
    after = {image_id: stack.labels.get(stack.pid, image_id) for image_id in ids}
    for image_id in ids:
        if before[image_id].class_label is not None:  # a person's label: same class, source, rev, no guess
            assert after[image_id] == before[image_id]
            assert after[image_id].suggestions == ()
            continue
        assert (after[image_id].rev, after[image_id].image_classes) == (before[image_id].rev, ())
        assert after[image_id].reference == before[image_id].reference
        guess = after[image_id].suggestions[0]
        assert guess["model"] == 1 and guess["level"] in LEVELS and len(guess["top"]) == 3
        assert len(guess["near"]) == 3 and {item["class"] for item in guess["near"]} <= set(stack.class_ids)
    assert set(stack.labels.support(stack.pid)) == {i for i in ids if before[i].class_label is not None}
    assert Counter(stack.labels.support(stack.pid).values()) == {class_id: 4 for class_id in stack.class_ids}
    assert reference_rows([ids[0]], {ids[0]: None}) == ([], [])


def test_the_support_is_what_a_person_made_corrected_or_confirmed_never_a_reference(stack):
    ids, truth = stack.populate(per_class=12, teach=3, references=9)
    stack.learn()
    guessed = next(i for i in ids if stack.labels.get(stack.pid, i).suggestions)
    stack.labels.set_class(stack.pid, guessed, truth[guessed], 0, CONFIRMED)
    state = learn_state(stack.images, stack.labels, stack.pid, "classification")
    assert state.support == 10 and state.latest == 1 and state.new_since_last == 1
    second = stack.learn()
    assert second.result["model"] == 2 and second.result["support"] == 10
    assert second.result["measure"]["n"] == 9 * 3 - 1  # the reference a person labelled left the evaluation


def test_learning_again_makes_a_new_card_and_leaves_the_old_one_as_it_was(stack):
    stack.populate(per_class=12, teach=4, references=6)
    first = stack.learn()
    project = stack.images.projects.path_of(stack.pid)
    before = card_path(project, 1).read_bytes()
    second = stack.learn(again=True)
    assert (first.result["model"], second.result["model"]) == (1, 2)
    assert card_path(project, 1).read_bytes() == before
    assert [card["number"] for card in list_cards(project)] == [1, 2]
    suggestion = stack.labels.get(
        stack.pid, next(iter(stack.labels.list_images(stack.pid, "unlabeled", 0, 1)[1]))[0].id
    )
    assert suggestion.suggestions[0]["model"] == 2  # the new round replaced the guess


def test_the_same_examples_give_the_same_model_and_the_same_numbers(stack):
    stack.populate(per_class=14, teach=4, references=10)
    first, second = stack.learn().result, stack.learn(again=True).result
    for key in ("head", "support", "per_class", "levels", "suggested", "measure", "extractor_fp"):
        assert first[key] == second[key]
    cards = list_cards(stack.images.projects.path_of(stack.pid))
    assert cards[0]["head"] == cards[1]["head"]
    assert cards[0]["support"]["fingerprint"] == cards[1]["support"]["fingerprint"]
    assert support_fingerprint("x", {"a": "c1"}) != support_fingerprint("x", {"a": "c2"})
    assert support_fingerprint("x", {"a": "c1", "b": "c2"}) == support_fingerprint(
        "x", {"b": "c2", "a": "c1"}
    )


def test_with_few_reference_images_per_class_the_measure_says_not_enough_data(stack):
    stack.populate(per_class=12, teach=4, references=5)
    measure = stack.learn().result["measure"]
    assert measure["status"] == NOT_ENOUGH_DATA and measure["n"] == 15 and "accuracy" not in measure
    assert all(item["enough"] is False for item in measure["classes"])


def test_an_image_kept_to_measure_nearly_the_same_as_an_example_is_left_out_of_the_measure(stack):
    ids, _ = stack.populate(per_class=16, teach=4, references=12)  # per class: 4 examples, then 12 to measure
    rose, tulip = ids[:16], ids[16:32]
    groups = {
        rose[4]: "g1",  # one Rose kept to measure is a near-copy of a Rose example
        rose[0]: "g1",
        tulip[5]: "g2",  # two Tulips kept to measure are near-copies of one Tulip example
        tulip[6]: "g2",
        tulip[1]: "g2",
        rose[7]: "g3",  # two images kept to measure alike, with no example: both stay
        rose[8]: "g3",
    }
    save_groups(stack.images.projects.path_of(stack.pid), "fp", 0.95, groups)
    measure = stack.learn().result["measure"]
    assert measure["status"] == MEASURED and measure["n"] == 36 - 3
    assert measure["similar_to_example"] == 3 and measure["without_embedding"] == 0
    by_class = {item["class"]: item["n"] for item in measure["classes"]}
    assert by_class == dict(zip(stack.class_ids, [11, 10, 12], strict=True))
    assert measure["groups"] == 33 - 1  # rose[7] and rose[8] are drawn together


def test_without_references_the_measure_is_empty_but_the_suggestions_are_written(stack):
    stack.populate(per_class=10, teach=4, references=0)
    result = stack.learn().result
    assert result["measure"]["status"] == "none" and result["measure"]["n"] == 0 and result["suggested"] == 18


def test_two_classes_with_two_examples_are_needed_before_queueing_anything(stack):
    stack.populate(per_class=6, teach=0, references=0)
    state = learn_state(stack.images, stack.labels, stack.pid, "classification")
    assert (state.can_learn, state.classes_ready, state.support) == (False, 0, 0)
    with pytest.raises(NotEnoughExamples):
        submit_learn(stack.scheduler, stack.images, stack.labels, stack.components, stack.devices, stack.pid)
    ids = list(stack.images.load(stack.pid))
    stack.labels.set_class(stack.pid, ids[0], stack.class_ids[0], 0)
    stack.labels.set_class(stack.pid, ids[1], stack.class_ids[0], 0)
    stack.labels.set_class(stack.pid, ids[6], stack.class_ids[1], 0)  # one example in the second class
    assert learn_state(stack.images, stack.labels, stack.pid, "classification").classes_ready == 1
    with pytest.raises(NotEnoughExamples):
        submit_learn(stack.scheduler, stack.images, stack.labels, stack.components, stack.devices, stack.pid)
    assert stack.scheduler.list() == []


def test_images_without_an_embedding_are_embedded_first_and_the_learning_follows(stack):
    ids = stack.add_images(12)
    for number, image_id in enumerate(ids[:6]):
        stack.labels.set_class(stack.pid, image_id, stack.class_ids[number % 3], 0)
    job = submit_learn(
        stack.scheduler,
        stack.images,
        stack.labels,
        stack.components,
        stack.devices,
        stack.pid,
        component_id="fakenet",
        limits=FAST,
    )
    assert job.kind == "ml_embed" and job.lane == best_device(stack.devices.get())
    embedded = stack.scheduler.wait(job.id, WAIT)
    assert embedded.state == "done" and embedded.result["embedded"] == 12
    follow = stack.scheduler.wait(embedded.result["next_job"], WAIT)
    assert (follow.kind, follow.state) == (LEARN, "done"), (follow.error_code, follow.error_params)
    assert follow.result["support"] == 6 and follow.result["suggested"] == 6
    assert follow.params["extractor_fp"] == embedded.result["extractor_fp"]
    again = submit_learn(
        stack.scheduler,
        stack.images,
        stack.labels,
        stack.components,
        stack.devices,
        stack.pid,
        component_id="fakenet",
        again=True,
    )
    assert again.kind == LEARN  # everything has an embedding now: no second embedding job
    stack.scheduler.wait(again.id, WAIT)


def test_two_learnings_asked_at_once_queue_one_embedding_then_one_learning(stack, at_once):
    ids = stack.add_images(12)
    for number, image_id in enumerate(ids[:6]):
        stack.labels.set_class(stack.pid, image_id, stack.class_ids[number % 3], 0)
    args = (stack.scheduler, stack.images, stack.labels, stack.components, stack.devices, stack.pid)
    with stack.scheduler.hold():
        embeds = at_once(stack.scheduler, partial(submit_learn, *args, component_id="fakenet", limits=FAST))
    assert len(embeds) == 2 and embeds[0].id == embeds[1].id and embeds[0].kind == "ml_embed"
    embedded = stack.scheduler.wait(embeds[0].id, WAIT)
    stack.scheduler.wait(embedded.result["next_job"], WAIT)
    with stack.scheduler.hold():  # everything has an embedding now: the learning itself
        learns = at_once(stack.scheduler, partial(submit_learn, *args, component_id="fakenet", again=True))
    assert len(learns) == 2 and learns[0].id == learns[1].id and learns[0].kind == LEARN
    stack.scheduler.wait(learns[0].id, WAIT)
    assert [job.kind for job in stack.scheduler.list(stack.pid)] == [LEARN, LEARN, "ml_embed"]


def test_the_same_learning_is_not_queued_twice_while_it_waits_or_runs(stack):
    ids = stack.add_images(12)
    for number, image_id in enumerate(ids[:6]):
        stack.labels.set_class(stack.pid, image_id, stack.class_ids[number % 3], 0)
    args = (stack.scheduler, stack.images, stack.labels, stack.components, stack.devices, stack.pid)
    first = submit_learn(*args, component_id="fakenet", limits=FAST)
    twin = submit_learn(*args, component_id="fakenet", limits=FAST)
    assert (first.kind, twin.id) == ("ml_embed", first.id)  # the embedding that queues the learning
    assert first.params["learn_type"] == "classification"
    assert first.params["step_of"] == "learn_and_suggest"  # the reading is named as the learning
    other = submit_learn(*args, component_id="fakenet", limits=FAST, head="knn")
    assert other.id != first.id  # another head is another job
    embedded = stack.scheduler.wait(first.id, WAIT)
    other_done = stack.scheduler.wait(other.id, WAIT)
    follow = stack.scheduler.wait(embedded.result["next_job"], WAIT)
    assert follow.state == "done"
    stack.scheduler.wait(other_done.result["next_job"], WAIT)
    assert stack.scheduler.find_active(LEARN, stack.pid, {}) is None


def test_a_cancelled_embedding_does_not_queue_the_learning(stack, tmp_path, component_kit):
    slow = Components((component_kit.write(tmp_path / "slow", model="slow"),))
    ids = stack.add_images(16)
    for number, image_id in enumerate(ids[:6]):
        stack.labels.set_class(stack.pid, image_id, stack.class_ids[number % 2], 0)
    job = submit_learn(
        stack.scheduler,
        stack.images,
        stack.labels,
        slow,
        stack.devices,
        stack.pid,
        component_id="fakenet",
        limits=FAST,
    )
    while stack.scheduler.get(job.id).done < 4:
        threading.Event().wait(0.02)
    stack.scheduler.cancel(job.id)
    done = stack.scheduler.wait(job.id, WAIT)
    assert done.state == "cancelled" and "next_job" not in done.result
    assert [item.kind for item in stack.scheduler.list()] == ["ml_embed"]


def test_the_weights_consent_is_asked_only_when_images_need_embedding(stack, tmp_path, component_kit):
    weights = {
        "file": "m.bin",
        "repo": "o/n",
        "revision": "a" * 40,
        "sha256": "b" * 64,
        "bytes": 5,
        "licence": "X",
    }
    heavy = Components((component_kit.write(tmp_path / "heavy", weights),))
    stack.populate(per_class=6, teach=2, references=0)  # embedded with the (weightless) fake fingerprint
    with pytest.raises(WeightsConsentRequired):
        submit_learn(
            stack.scheduler,
            stack.images,
            stack.labels,
            heavy,
            stack.devices,
            stack.pid,
            component_id="fakenet",
        )
    ready = submit_learn(
        stack.scheduler,
        stack.images,
        stack.labels,
        stack.components,
        stack.devices,
        stack.pid,
        component_id="fakenet",
    )
    assert ready.kind == LEARN
    stack.scheduler.wait(ready.id, WAIT)


def test_the_incremental_protocol_never_loses_what_was_learned(stack):
    """One project grows 10 -> 20 -> 30 examples per class; a third class appears only in round 3."""
    per_class, references, tolerance = 40, 10, 0.15
    ids = stack.add_images(per_class * len(CLASS_NAMES))
    kinds = np.repeat(np.arange(len(CLASS_NAMES)), per_class)
    stack.embed_with_structure(ids, kinds, noise=2.5)
    positions = np.tile(np.arange(per_class), len(CLASS_NAMES))
    for image_id, kind, position in zip(ids, kinds, positions, strict=True):
        if position >= per_class - references:  # the same reference images in every round
            stack.labels.import_references(
                stack.pid, [ClassImport(image_id, stack.class_ids[int(kind)])], "measure_some"
            )
    rounds = []
    taught = set()
    for number, per_round in enumerate((10, 20, 30), start=1):
        active = range(len(CLASS_NAMES)) if number == 3 else range(len(CLASS_NAMES) - 1)
        for image_id, kind, position in zip(ids, kinds, positions, strict=True):
            limit = 10 if kind == len(CLASS_NAMES) - 1 else per_round  # the new class starts with 10
            if kind in active and position < limit and image_id not in taught:
                stack.labels.set_class(stack.pid, image_id, stack.class_ids[int(kind)], 0)
                taught.add(image_id)  # every round keeps all the previous labels
        done = stack.learn()
        assert done.state == "done", (done.error_code, done.error_params)
        assert done.result["support"] == len(taught)
        measured = done.result["measure"]
        assert measured["status"] == MEASURED and measured["n"] == references * len(CLASS_NAMES)
        rounds.append(
            (
                measured["macro_f1"]["value"],
                {row["class"]: row["recall"]["value"] for row in measured["classes"]},
            )
        )
    new_class = stack.class_ids[-1]
    for (before_f1, before_recall), (after_f1, after_recall) in zip(rounds, rounds[1:], strict=False):
        assert after_f1 >= before_f1 - tolerance
        for class_id, recall in before_recall.items():
            if class_id != new_class:
                assert after_recall[class_id] >= recall - tolerance, class_id
    assert rounds[0][1][new_class] == 0.0 and rounds[1][1][new_class] == 0.0
    assert rounds[2][1][new_class] > 0.8 and rounds[2][0] > rounds[1][0]


def test_the_rotation_option_gets_its_own_embeddings_and_the_card_says_so(stack):
    ids = stack.add_images(12)
    for number, image_id in enumerate(ids[:6]):
        stack.labels.set_class(stack.pid, image_id, stack.class_ids[number % 3], 0)
    plain = choose_extractor(stack.components.get("fakenet"), None, "cpu")
    turned = choose_extractor(stack.components.get("fakenet"), None, "cpu", views=4)
    assert plain.fingerprint != turned.fingerprint and turned.views == 4
    store = EmbeddingStore(stack.scheduler.workspace.root, plain.fingerprint)
    stack.embed_with_structure(ids, np.arange(12) % 3)
    assert store.missing(ids) == []
    job = submit_learn(
        stack.scheduler,
        stack.images,
        stack.labels,
        stack.components,
        stack.devices,
        stack.pid,
        component_id="fakenet",
        limits=FAST,
        views=4,
    )
    assert job.kind == "ml_embed" and job.params["views"] == 4  # the plain cache does not serve this variant
    embedded = stack.scheduler.wait(job.id, WAIT)
    assert embedded.state == "done" and embedded.result["embedded"] == 12
    follow = stack.scheduler.wait(embedded.result["next_job"], WAIT)
    assert follow.state == "done" and follow.result["extractor_fp"] == turned.fingerprint
    card = list_cards(stack.images.projects.path_of(stack.pid))[-1]
    assert card["extractor"]["views"] == 4 and card["extractor"]["fingerprint"] == turned.fingerprint
    assert store.missing(ids) == []  # the plain embeddings were kept
    assert card["head"]["likely"]["status"] == "too_few_examples"


def test_the_answers_are_kept_and_only_the_current_version_writes_suggestions(stack):
    ids, truth = stack.populate(per_class=12, teach=4, references=6)
    project = stack.images.projects.path_of(stack.pid)
    first = stack.learn().result
    assert first["suggested"] == 24 and len(read_answers(project, 1)) == 24
    write_current(project, "classification", 1)
    second = stack.learn(again=True).result
    assert second["model"] == 2 and second["suggested"] == 0  # version 1 is current: nothing replaced
    open_image = next(image for image in ids if stack.labels.get(stack.pid, image).suggestions)
    assert stack.labels.get(stack.pid, open_image).suggestions[0]["model"] == 1
    assert len(read_answers(project, 2)) == 24


def test_the_order_is_kept_without_the_images_kept_to_measure(stack):
    ids, truth = stack.populate(per_class=12, teach=4, references=6)
    project = stack.images.projects.path_of(stack.pid)
    stack.learn()
    order = read_order(project, 1)
    held = {image for image in ids if stack.labels.get(stack.pid, image).reference is not None}
    taught = {image for image in ids if stack.labels.get(stack.pid, image).image_classes}
    assert len(held) == 18 and len(order) == 6
    assert {image for image, _ in order} == set(ids) - held - taught
    assert all(reason is None or reason in REASONS for _, reason in order)


def test_the_card_names_the_family_that_learned_and_each_family_is_its_own_job(stack):
    stack.populate(per_class=12, teach=4, references=8)
    licence = {"code": "Apache-2.0", "weights": "CC-BY-NC", "research_only": True}
    siglip = MemoryFamily("cls-memory-siglip2", 1, "fakenet", licence=licence)
    done = stack.learn(family=siglip)
    assert done.state == "done", (done.error_code, done.error_params)
    assert done.params["family"] == "cls-memory-siglip2" and done.result["family"] == "cls-memory-siglip2"
    card = list_cards(stack.images.projects.path_of(stack.pid))[0]
    assert (card["family"], card["family_version"]) == ("cls-memory-siglip2", 1)
    # the card records the licences of the family, as the cards of the other types do
    assert card["licences"] == ["Apache-2.0", "CC-BY-NC"] and card["research_only"] is True
    assert stack.learn().result["family"] == FAMILY_ID  # no family named: the DINOv2 memory family


def test_every_learning_from_examples_writes_its_run_from_the_start(stack, monkeypatch):
    stack.populate(per_class=8, teach=4, references=4)
    project_dir = stack.images.projects.path_of(stack.pid)
    first = stack.learn()
    assert first.state == "done"
    (run,) = list_runs(project_dir, "classification")
    assert (run["kind"], run["seq"], run["origin"], run["state"], run["model"]) == (
        "memory",
        1,
        "train",
        "done",
        1,
    )
    assert run["device"] == "cpu"  # the head is fitted by the light lane
    assert run["step"] == learn_module.WRITING and run["support"] == {"images": 12} and run["finished"]
    assert run["family"] == FAMILY_ID and run["params"]["head"] == "auto" and run["history"] == []
    monkeypatch.setattr(learn_module, "fit", broken_fit)
    failed = stack.learn(again=True)
    assert failed.state == "failed" and failed.error_code == "not_enough_examples"
    latest = list_runs(project_dir, "classification")[0]
    assert (latest["seq"], latest["state"], latest["error"], latest["model"]) == (
        2,
        "failed",
        "not_enough_examples",
        None,
    )
    assert latest["error_params"] == {"classes": 1, "minimum": 2, "per_class": 2}  # the message is whole


def broken_fit(*_):
    raise NotEnoughExamples(1, 2, 2)


def test_the_head_leaves_out_the_near_duplicate_group_of_each_example(stack, monkeypatch):
    ids, _ = stack.populate(per_class=8, teach=4, references=4)
    save_groups(stack.images.projects.path_of(stack.pid), "fp", 0.95, {ids[0]: "g1", ids[1]: "g1"})
    seen = []
    monkeypatch.setattr(learn_module, "fit", lambda *args: seen.append(args) or fit(*args))
    assert stack.learn().state == "done"
    (_, _, _, groups) = seen[0]
    assert groups.count("g1") == 2 and len(set(groups)) == len(groups) - 1


def test_learning_with_nothing_new_adds_no_copy_unless_asked_again(stack):
    ids, truth = stack.populate(per_class=12, teach=4, references=6)
    assert stack.learn().result["model"] == 1
    with pytest.raises(NothingNew) as caught:
        stack.learn()
    assert caught.value.params == {"model": 1}
    assert stack.learn(head="knn").result["model"] == 2  # another head is another setting
    unlabeled = next(iter(stack.labels.list_images(stack.pid, "unlabeled", 0, 1)[1]))[0].id
    stack.labels.set_class(stack.pid, unlabeled, truth[unlabeled], 0)
    assert stack.learn().result["model"] == 3  # a label changed: something new
    assert stack.learn(again=True).result["model"] == 4
    project = stack.images.projects.path_of(stack.pid)
    assert [card["number"] for card in list_cards(project)] == [1, 2, 3, 4]
