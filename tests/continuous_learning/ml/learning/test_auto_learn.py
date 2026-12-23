import sys
import threading
from datetime import datetime, timedelta
from functools import partial
from pathlib import Path

import pytest
from tests.continuous_learning.ml.anomaly.test_learn import AnomalyKit
from tests.continuous_learning.ml.segmentation.test_segment import SegmentKit

from continuous_learning.core.errors_ml import NotEnoughExamples
from continuous_learning.core.errors_projects import ProjectNotFound
from continuous_learning.core.job import FINISHED_STATES
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.boxes.boxes import BoxInput
from continuous_learning.labeling.classes.constants import HUMAN
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.catalog.components import Components
from continuous_learning.ml.catalog.families import Families
from continuous_learning.ml.detection import detect
from continuous_learning.ml.embeddings.embed import EMBED
from continuous_learning.ml.envs.devices import DeviceProbe
from continuous_learning.ml.learning import auto_learn, finetune
from continuous_learning.ml.learning.auto_learn import COOLDOWN, AutoLearn, AutoMemory
from continuous_learning.ml.learning.auto_learn_setting import (
    AutoLearnSetting,
    write_auto_learn,
)
from continuous_learning.ml.learning.auto_learn_state import MIN_BOX_SUPPORT
from continuous_learning.ml.learning.learn import LEARN
from continuous_learning.ml.versions.models import list_cards
from continuous_learning.ml.versions.versions import list_runs, read_current, write_current
from continuous_learning.projects.classes import Classes
from continuous_learning.projects.image_records import Candidate
from continuous_learning.projects.project_models import ANOMALY
from continuous_learning.projects.projects import Projects

WAIT = 60

TYPE = "classification"
BOXES = "detection"


def states(kit):
    return kit.auto().state(kit.pid, TYPE)


def test_a_type_that_is_off_never_learns_on_its_own(auto_kit):
    auto_kit.ready()
    write_auto_learn(auto_kit.project_dir, TYPE, AutoLearnSetting(False, 5))
    auto_kit.label(10)
    assert auto_kit.auto().check(auto_kit.pid, TYPE).state == "off"
    assert auto_kit.started() == []


def test_before_the_first_version_nothing_starts_and_the_card_says_why(auto_kit):
    auto_kit.add(14)
    auto_kit.label(36)
    auto_kit.enable()
    assert auto_kit.auto().check(auto_kit.pid, TYPE).state == "no_version"
    assert auto_kit.started() == []


def test_below_thirty_examples_nothing_starts(auto_kit):
    auto_kit.add(14)
    auto_kit.label(21)
    assert auto_kit.learn().state == "done"
    auto_kit.enable()
    auto_kit.label(6)  # 27 examples: more than N, still fewer than 30
    result = auto_kit.auto().check(auto_kit.pid, TYPE)
    assert (result.state, result.support, result.count) == ("below_min", 27, 6)
    assert auto_kit.started() == []


def test_fewer_new_examples_than_n_only_count(auto_kit):
    auto_kit.ready(every=5)
    auto_kit.label(4)
    result = auto_kit.auto().check(auto_kit.pid, TYPE)
    assert (result.state, result.count, result.every, result.since) == ("counting", 4, 5, 1)
    assert auto_kit.started() == []


def test_crossing_n_queues_exactly_one_light_job_with_origin_auto(auto_kit):
    auto_kit.ready(every=5)
    auto_kit.label(5)
    result = auto_kit.auto().check(auto_kit.pid, TYPE)
    assert result.state == "queued"
    (job,) = auto_kit.started()
    assert job.kind == LEARN and job.lane == "light" and job.params["origin"] == "auto"
    done = auto_kit.scheduler.wait(job.id, WAIT)
    assert done.state == "done" and done.result["support"] == 41
    cards = list_cards(auto_kit.project_dir, TYPE)
    assert [card["number"] for card in cards] == [1, 2] and cards[-1]["support"]["n"] == 41
    origins = sorted(run["origin"] for run in list_runs(auto_kit.project_dir, TYPE))
    assert origins == ["auto", "train"]


def test_two_quick_writes_give_one_job(auto_kit):
    auto_kit.ready(every=5)
    auto_kit.label(6)
    checks = [threading.Thread(target=auto_kit.check_now) for _ in range(2)]
    for thread in checks:
        thread.start()
    for thread in checks:
        thread.join(WAIT)
    assert len(auto_kit.started()) == 1
    auto_kit.label(1)
    assert auto_kit.auto().check(auto_kit.pid, TYPE).state in ("queued", "running", "counting")
    assert len(auto_kit.started()) == 1


def test_a_learning_that_waits_or_runs_blocks_the_next_one(auto_kit):
    auto_kit.ready(every=5)
    release = threading.Event()
    held = auto_kit.scheduler.submit(
        LEARN, lambda context: release.wait(WAIT) and {}, auto_kit.pid, {"type": TYPE}, lane="light"
    )
    auto_kit.label(5)
    result = auto_kit.auto().check(auto_kit.pid, TYPE)
    assert result.state in ("queued", "running") and result.next == 2
    assert result.since == 1  # the version it builds on, never the one it makes
    assert auto_kit.started() == []
    release.set()
    auto_kit.scheduler.wait(held.id, WAIT)


def test_an_older_version_kept_current_pauses_it(auto_kit):
    auto_kit.ready(every=5)
    auto_kit.label(10)
    assert auto_kit.learn().state == "done"  # version 2, the newest
    write_current(auto_kit.project_dir, TYPE, 1)
    auto_kit.label(10)
    result = auto_kit.auto().check(auto_kit.pid, TYPE)
    assert (result.state, result.current) == ("pinned", 1)
    assert auto_kit.started() == []


def test_the_newest_version_being_current_does_not_pause_it(auto_kit):
    auto_kit.ready(every=5)
    write_current(auto_kit.project_dir, TYPE, 1)
    auto_kit.label(10)
    result = auto_kit.auto().check(auto_kit.pid, TYPE)
    assert result.state in ("queued", "running")
    (job,) = auto_kit.started()
    assert auto_kit.scheduler.wait(job.id, WAIT).state == "done"
    assert read_current(auto_kit.project_dir, TYPE) == 1  # the new version waits for a person


def test_images_without_an_embedding_queue_no_embedding_and_pause(auto_kit):
    auto_kit.ready(every=5)
    auto_kit.add(2, embed=False)
    auto_kit.label(5)
    result = auto_kit.auto().check(auto_kit.pid, TYPE)
    assert (result.state, result.missing) == ("not_embedded", 6)
    assert [job for job in auto_kit.scheduler.list(auto_kit.pid) if job.kind == EMBED] == []
    assert auto_kit.started() == []


def test_without_the_weights_nothing_is_downloaded_and_it_pauses(auto_kit, monkeypatch):
    auto_kit.ready(every=5)
    monkeypatch.setattr(auto_learn, "is_cached", lambda *_: False)
    auto_kit.label(5)
    assert auto_kit.auto().check(auto_kit.pid, TYPE).state == "no_weights"
    assert auto_kit.started() == []


def test_a_cooldown_follows_an_automatic_learning(auto_kit):
    auto_kit.ready(every=5)
    auto_kit.label(5)
    assert auto_kit.auto().check(auto_kit.pid, TYPE).state == "queued"
    (job,) = auto_kit.started()
    done = auto_kit.scheduler.wait(job.id, WAIT)
    assert done.state in FINISHED_STATES
    auto_kit.label(5)
    auto_kit.moment = datetime.fromisoformat(done.finished) + timedelta(seconds=COOLDOWN / 2)
    assert auto_kit.auto().check(auto_kit.pid, TYPE).state == "counting"
    assert len(auto_kit.started()) == 1
    auto_kit.moment += timedelta(seconds=COOLDOWN)
    assert auto_kit.auto().check(auto_kit.pid, TYPE).state == "queued"
    assert len(auto_kit.started()) == 2


def test_a_failure_does_not_loop_and_the_next_attempt_comes_after_n_more_examples(auto_kit, monkeypatch):
    auto_kit.ready(every=5)
    calls = []
    monkeypatch.setattr(auto_learn, "submit_learn", partial(refuse, calls))
    auto_kit.label(5)
    result = auto_kit.auto().check(auto_kit.pid, TYPE)
    assert (result.state, result.reason) == ("error", "not_enough_examples") and calls == ["auto"]
    auto_kit.label(4)
    assert auto_kit.auto().check(auto_kit.pid, TYPE).state == "error"
    assert len(calls) == 1
    auto_kit.label(1)
    assert auto_kit.auto().check(auto_kit.pid, TYPE).state == "error"
    assert len(calls) == 2


def refuse(calls, *args, origin, **kwargs):
    calls.append(origin)
    raise NotEnoughExamples(1, 2, 2)


def test_the_state_never_starts_anything(auto_kit):
    auto_kit.ready(every=5)
    auto_kit.label(12)
    assert states(auto_kit).state == "counting" and states(auto_kit).count == 12
    assert auto_kit.started() == []


def test_an_unknown_project_is_refused(auto_kit):
    with pytest.raises(ProjectNotFound):
        auto_kit.auto().check("p9999", TYPE)


class BoxKit:
    """A project of boxes and the in-tree catalogue (``fake-detect`` trains for real)."""

    def __init__(self, workspace, folder, make_image):
        self.projects = Projects(workspace)
        self.images = Images(self.projects)
        self.labels = Labels(self.projects, self.images)
        self.classes = Classes(self.projects, self.labels.count_class)
        self.scheduler = Scheduler(workspace)
        self.scheduler.start()
        self.devices = DeviceProbe(Path(sys.executable), ["numpy"])
        self.families = Families()
        self.memory = AutoMemory()
        self.folder = folder
        self.make_image = make_image
        self.seed = 0
        self.pid = self.projects.create("Parts", types=["detection"]).id
        self.class_ids = [
            self.classes.add(self.pid, name, annotation_type=BOXES).id for name in ("Scratch", "Dent")
        ]
        self.project_dir = self.projects.path_of(self.pid)

    def auto(self):
        return AutoLearn(
            self.memory,
            self.scheduler,
            self.images,
            self.labels,
            Components(),
            self.devices,
            families=self.families,
        )

    def add(self, count, complete=True):
        paths = []
        for _ in range(count):
            self.seed += 1
            paths.append(self.make_image(self.folder / f"{self.seed}.jpg", seed=self.seed, size=(80, 60)))
        self.images.ingest(
            self.pid, [Candidate(path, path.name, "src") for path in paths], lambda *_: None, lambda: False
        )
        by_name = {record.name: image_id for image_id, record in self.images.load(self.pid).items()}
        boxes = [
            BoxInput(None, self.class_ids[0], (0.1, 0.1, 0.3, 0.3), HUMAN),
            BoxInput(None, self.class_ids[1], (0.55, 0.5, 0.35, 0.4), HUMAN),
        ]
        for path in paths:
            self.labels.set_boxes(self.pid, by_name[path.name], boxes, 0, complete=complete)

    def first_version(self):
        job = detect.submit_train(
            self.scheduler,
            self.images,
            self.labels,
            self.families,
            self.devices,
            self.pid,
            family_id="fake-detect",
        )
        assert self.scheduler.wait(job.id, WAIT).state == "done"

    def started(self):
        return [job for job in self.scheduler.list(self.pid) if job.params.get("origin") == "auto"]


@pytest.fixture
def box_kit(tmp_path, make_image):
    with Workspace.open(tmp_path / "ws") as workspace:
        kit = BoxKit(workspace, tmp_path / "src", make_image)
        yield kit
        kit.scheduler.shutdown()


def test_a_type_of_boxes_counts_new_complete_images_and_trains_again_with_origin_auto(box_kit):
    box_kit.add(MIN_BOX_SUPPORT - 1)
    write_auto_learn(box_kit.project_dir, BOXES, AutoLearnSetting(True, 5))
    assert box_kit.auto().check(box_kit.pid, BOXES).state == "below_min"
    box_kit.add(1)
    assert box_kit.auto().check(box_kit.pid, BOXES).state == "no_version"
    box_kit.first_version()
    box_kit.add(4)
    box_kit.add(3, complete=False)  # In progress: not an example yet
    counting = box_kit.auto().check(box_kit.pid, BOXES)
    assert (counting.state, counting.count, counting.support) == ("counting", 4, MIN_BOX_SUPPORT + 4)
    box_kit.add(1)
    assert box_kit.auto().check(box_kit.pid, BOXES).state == "queued"
    (job,) = box_kit.started()
    assert (job.kind, job.params["family"], job.params["type"]) == ("ml_train", "fake-detect", BOXES)
    assert box_kit.auto().check(box_kit.pid, BOXES).state in ("queued", "running")
    assert box_kit.scheduler.wait(job.id, WAIT).state == "done"
    origins = sorted(run["origin"] for run in list_runs(box_kit.project_dir, BOXES))
    assert origins == ["auto", "train"]
    assert box_kit.auto().check(box_kit.pid, BOXES).state == "counting"  # the cooldown, then 0 new images


def test_a_type_of_boxes_pauses_without_the_weights(box_kit, monkeypatch):
    box_kit.add(MIN_BOX_SUPPORT)
    box_kit.first_version()
    write_auto_learn(box_kit.project_dir, BOXES, AutoLearnSetting(True, 5))
    box_kit.add(5)
    monkeypatch.setattr(auto_learn, "missing_weights", lambda *_: [("sam21", "tiny")])
    assert box_kit.auto().check(box_kit.pid, BOXES).state == "no_weights"
    assert box_kit.started() == []


def test_a_type_of_boxes_whose_family_is_gone_says_so(box_kit, monkeypatch):
    box_kit.add(MIN_BOX_SUPPORT)
    box_kit.first_version()
    write_auto_learn(box_kit.project_dir, BOXES, AutoLearnSetting(True, 5))
    box_kit.add(5)
    monkeypatch.setattr(auto_learn, "choose", partial(refuse, [], origin=None))
    found = box_kit.auto().check(box_kit.pid, BOXES)
    assert (found.state, found.reason) == ("error", "not_enough_examples")
    monkeypatch.undo()
    monkeypatch.setattr(auto_learn, "submit_train", partial(refuse, [], origin=None))
    failed = box_kit.auto().check(box_kit.pid, BOXES)
    assert (failed.state, failed.reason) == ("error", "not_enough_examples")


SEGMENTATION = "segmentation"


@pytest.fixture
def seg_kit(tmp_path, make_image):
    with Workspace.open(tmp_path / "ws") as workspace:
        kit = SegmentKit(workspace, tmp_path / "src", make_image)
        kit.memory = AutoMemory()
        yield kit
        kit.scheduler.shutdown()


def seg_auto(kit):
    return AutoLearn(
        kit.memory, kit.scheduler, kit.images, kit.labels, Components(), kit.devices, families=kit.families
    )


def seg_started(kit):
    return [job for job in kit.scheduler.list(kit.pid) if job.params.get("origin") == "auto"]


def test_a_segmentation_type_counts_new_complete_images_and_trains_again_with_origin_auto(seg_kit):
    seg_kit.populate(MIN_BOX_SUPPORT - 1, 0)
    write_auto_learn(seg_kit.project_dir, SEGMENTATION, AutoLearnSetting(True, 5))
    assert seg_auto(seg_kit).check(seg_kit.pid, SEGMENTATION).state == "below_min"
    seg_kit.populate(1, 0)
    assert seg_auto(seg_kit).check(seg_kit.pid, SEGMENTATION).state == "no_version"
    assert seg_kit.scheduler.wait(seg_kit.train().id, WAIT).state == "done"
    seg_kit.populate(4, 0)
    counting = seg_auto(seg_kit).check(seg_kit.pid, SEGMENTATION)
    assert (counting.state, counting.count, counting.support) == ("counting", 4, MIN_BOX_SUPPORT + 4)
    seg_kit.populate(1, 0)
    assert seg_auto(seg_kit).check(seg_kit.pid, SEGMENTATION).state == "queued"
    (job,) = seg_started(seg_kit)
    assert (job.kind, job.params["family"], job.params["type"]) == ("ml_train", "fake-instance", SEGMENTATION)
    assert seg_kit.scheduler.wait(job.id, WAIT).state == "done"
    origins = sorted(run["origin"] for run in list_runs(seg_kit.project_dir, SEGMENTATION))
    assert origins == ["auto", "train"]


def test_a_segmentation_type_whose_family_is_not_a_segmenter_says_so(seg_kit):
    seg_kit.populate(MIN_BOX_SUPPORT, 0)
    assert seg_kit.scheduler.wait(seg_kit.train().id, WAIT).state == "done"
    write_auto_learn(seg_kit.project_dir, SEGMENTATION, AutoLearnSetting(True, 5))
    seg_kit.populate(5, 0)
    card_path = seg_kit.project_dir / "models" / "m1" / "card.json"
    card_path.write_text(
        card_path.read_text(encoding="utf-8").replace('"fake-instance"', '"fake-detect"'), encoding="utf-8"
    )
    found = seg_auto(seg_kit).check(seg_kit.pid, SEGMENTATION)
    assert (found.state, found.reason) == ("error", "family_not_trainable")
    assert seg_started(seg_kit) == []


def test_a_segmentation_type_pauses_without_the_weights_and_a_refused_job_is_an_error(seg_kit, monkeypatch):
    seg_kit.populate(MIN_BOX_SUPPORT, 0)
    assert seg_kit.scheduler.wait(seg_kit.train().id, WAIT).state == "done"
    write_auto_learn(seg_kit.project_dir, SEGMENTATION, AutoLearnSetting(True, 5))
    seg_kit.populate(5, 0)
    monkeypatch.setattr(auto_learn, "missing_weights", lambda *_: [("sam21", "tiny")])
    assert seg_auto(seg_kit).check(seg_kit.pid, SEGMENTATION).state == "no_weights"
    monkeypatch.undo()
    monkeypatch.setattr(auto_learn.segment, "submit_train", partial(refuse, [], origin=None))
    failed = seg_auto(seg_kit).check(seg_kit.pid, SEGMENTATION)
    assert (failed.state, failed.reason) == ("error", "not_enough_examples")
    assert seg_started(seg_kit) == []


@pytest.fixture
def ano_kit(tmp_path, fake_components):
    with Workspace.open(tmp_path / "ws") as workspace:
        kit = AnomalyKit(workspace, fake_components, tmp_path / "src")
        kit.memory = AutoMemory()
        yield kit
        kit.scheduler.shutdown()


def ano_auto(kit):
    return AutoLearn(
        kit.memory, kit.scheduler, kit.images, kit.labels, kit.components, kit.devices, families=kit.families
    )


def ano_label(kit, count, defect=False, start=100):
    for index in range(start, start + count):
        image_id = kit.add(f"x{index}", f"xpart{index}", index, defect=defect)
        kit.label(image_id, kit.defect if defect else kit.normal)


def ano_open(kit, count=3):
    for index in range(count):
        kit.add(f"o{index}", f"opart{index}", 900 + index, defect=index == 0)


def ano_started(kit):
    return [job for job in kit.scheduler.list(kit.pid) if job.params.get("origin") == "auto"]


def test_the_anomaly_type_counts_new_normal_and_defect_images_and_learns_again_with_origin_auto(ano_kit):
    write_auto_learn(ano_kit.project_dir, ANOMALY, AutoLearnSetting(True, 5))
    ano_open(ano_kit)
    ano_label(ano_kit, 3)
    assert ano_auto(ano_kit).check(ano_kit.pid, ANOMALY).state == "below_min"  # fewer than 5 Normal images
    ano_label(ano_kit, 3, start=200)
    assert ano_auto(ano_kit).check(ano_kit.pid, ANOMALY).state == "no_version"
    assert ano_kit.learn().state == "done"
    ano_label(ano_kit, 2, defect=True, start=300)
    ano_label(ano_kit, 2, start=400)
    counting = ano_auto(ano_kit).check(ano_kit.pid, ANOMALY)
    assert (counting.state, counting.count, counting.support, counting.since) == ("counting", 4, 10, 1)
    ano_label(ano_kit, 1, defect=True, start=500)
    assert ano_auto(ano_kit).check(ano_kit.pid, ANOMALY).state == "queued"
    (job,) = ano_started(ano_kit)
    assert (job.kind, job.params["family"], job.params["type"]) == (LEARN, "ano-anomalydino", ANOMALY)
    assert ano_kit.scheduler.wait(job.id, WAIT).state == "done"
    origins = sorted(run["origin"] for run in list_runs(ano_kit.project_dir, ANOMALY))
    assert origins == ["auto", "train"]
    assert [card["number"] for card in list_cards(ano_kit.project_dir, ANOMALY)] == [1, 2]
    assert (
        ano_auto(ano_kit).check(ano_kit.pid, ANOMALY).state == "counting"
    )  # the cooldown, then 0 new images


def test_the_anomaly_type_pauses_without_the_weights_and_says_when_its_family_is_gone(ano_kit, monkeypatch):
    ano_open(ano_kit)
    ano_label(ano_kit, 6)
    assert ano_kit.learn().state == "done"
    write_auto_learn(ano_kit.project_dir, ANOMALY, AutoLearnSetting(True, 5))
    ano_label(ano_kit, 5, start=200)
    monkeypatch.setattr(auto_learn, "is_cached", lambda *_: False)
    assert ano_auto(ano_kit).check(ano_kit.pid, ANOMALY).state == "no_weights"
    monkeypatch.undo()
    monkeypatch.setattr(auto_learn.anomaly_learn, "choose", partial(refuse, [], origin=None))
    found = ano_auto(ano_kit).check(ano_kit.pid, ANOMALY)
    assert (found.state, found.reason) == ("error", "not_enough_examples")
    monkeypatch.undo()
    monkeypatch.setattr(auto_learn.anomaly_learn, "submit_learn", partial(refuse, [], origin=None))
    failed = ano_auto(ano_kit).check(ano_kit.pid, ANOMALY)
    assert (failed.state, failed.reason) == ("error", "not_enough_examples")
    assert ano_started(ano_kit) == []


def finetune_auto(kit):
    return AutoLearn(
        AutoMemory(),
        kit.scheduler,
        kit.images,
        kit.labels,
        kit.components,
        kit.devices,
        families=kit.families,
    )


def test_a_type_whose_newest_version_was_fine_tuned_trains_again_with_origin_auto(train_kit):
    ids, classes = train_kit.populate(per_class=12, teach=10, references=0)
    first = finetune.submit_train(
        *(train_kit.scheduler, train_kit.images, train_kit.labels, train_kit.families, train_kit.components),
        train_kit.devices,
        train_kit.pid,
        params={"epochs": 2},
    )
    assert train_kit.scheduler.wait(first.id, WAIT).state == "done"
    project_dir = train_kit.projects.path_of(train_kit.pid)
    write_auto_learn(project_dir, TYPE, AutoLearnSetting(True, 5))
    auto = finetune_auto(train_kit)
    unlabelled = [image_id for number, image_id in enumerate(ids) if number % 12 >= 10]
    for image_id in unlabelled[:4]:
        train_kit.labels.set_class(train_kit.pid, image_id, classes[image_id], 0)
    assert auto.check(train_kit.pid, TYPE).state == "counting"
    train_kit.labels.set_class(train_kit.pid, unlabelled[4], classes[unlabelled[4]], 0)
    assert auto.check(train_kit.pid, TYPE).state == "queued"
    (job,) = [job for job in train_kit.scheduler.list(train_kit.pid) if job.params.get("origin") == "auto"]
    assert (job.kind, job.params["family"]) == ("ml_train", "cls-finetune-timm")
    assert train_kit.scheduler.wait(job.id, WAIT).state == "done"
    origins = sorted(run["origin"] for run in list_runs(project_dir, TYPE))
    assert origins == ["auto", "train"]
    assert list_cards(project_dir, TYPE)[-1]["params"]["epochs"] == 2


def test_a_fine_tuned_type_pauses_without_the_weights_of_its_component(train_kit, monkeypatch):
    train_kit.populate(per_class=12, teach=10, references=0)
    first = finetune.submit_train(
        *(train_kit.scheduler, train_kit.images, train_kit.labels, train_kit.families, train_kit.components),
        train_kit.devices,
        train_kit.pid,
        params={"epochs": 2},
    )
    assert train_kit.scheduler.wait(first.id, WAIT).state == "done"
    write_auto_learn(train_kit.projects.path_of(train_kit.pid), TYPE, AutoLearnSetting(True, 5))
    monkeypatch.setattr(auto_learn, "missing_weights", lambda *_: [("fakenet", "tiny")])
    assert finetune_auto(train_kit).check(train_kit.pid, TYPE).state == "no_weights"
