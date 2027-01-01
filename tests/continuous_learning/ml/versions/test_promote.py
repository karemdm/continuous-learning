import threading
from functools import partial

import pytest

from continuous_learning.core.errors_ml import ModelNotFound
from continuous_learning.core.queue_file import QUEUE_FILE, read_queue
from continuous_learning.core.restart import Resume
from continuous_learning.core.scheduler import LIGHT
from continuous_learning.ml.versions import promote
from continuous_learning.ml.versions.history import read_events
from continuous_learning.ml.versions.models import reserve_number, write_card
from continuous_learning.ml.versions.promote import (
    APPLY,
    RESUME_APPLY,
    make_current,
    predict_masks,
    run_apply,
    submit_apply,
)
from continuous_learning.ml.versions.versions import read_current, write_answers, write_current

WAIT = 60


class Context:
    job_id = "j1"

    def __init__(self, cancel_after=None):
        self.calls = 0
        self.cancel_after = cancel_after

    def progress(self, done, total, unit="items", phase=None):
        self.calls += 1

    def cancelled(self):
        return self.cancel_after is not None and self.calls >= self.cancel_after


class BoxLabels:
    """A label store that records the writes of boxes ``run_apply`` makes."""

    def __init__(self):
        self.calls = []

    def suggest_boxes_many(self, project_id, answers, annotation_type):
        self.calls.append(("suggest", len(list(answers))))
        return 1

    def drop_suggestions(self, project_id, annotation_type, chosen):
        self.calls.append(("drop", annotation_type))
        return 0

    def link_suggestion_tracks(self, project_id, annotation_type):
        self.calls.append(("link", annotation_type))
        return 0


def version(kit, answers=None):
    project = kit.images.projects.path_of(kit.pid)
    number = reserve_number(project)
    write_card(project, number, {"type": "classification", "family": "cls-memory-dinov2"})
    if answers is not None:
        write_answers(project, number, answers)
    return number


def answers_for(ids, truth, level="likely"):
    return {
        image: {"class": truth[image], "score": 0.9, "level": level, "model": 1, "run": "j0"} for image in ids
    }


def after_both(meet, find, *args):
    """Look for a twin, then wait for the other call to look too, or a second when it cannot (it waits)."""
    found = find(*args)
    try:
        meet.wait()
    except threading.BrokenBarrierError:
        pass
    return found


def current(kit, number):
    return make_current(kit.scheduler, kit.images, kit.labels, kit.pid, "classification", number)


def test_making_a_version_current_writes_its_answers_as_suggestions(train_kit):
    ids, truth = train_kit.populate(per_class=3, teach=1, references=0)
    number = version(train_kit, answers_for(ids, truth))
    job = current(train_kit, number)
    assert job.kind == APPLY and job.lane == "light"
    done = train_kit.scheduler.wait(job.id, WAIT)
    assert (
        done.state == "done" and done.result["suggested"] == 6
    )  # the three labelled images keep their label
    assert train_kit.labels.get(train_kit.pid, ids[0]).suggestions == ()
    assert train_kit.labels.get(train_kit.pid, ids[1]).suggestions[0]["class"] == truth[ids[1]]
    assert read_current(train_kit.images.projects.path_of(train_kit.pid), "classification") == number


def test_making_the_current_version_current_again_adds_no_event_and_no_second_job(train_kit):
    ids, truth = train_kit.populate(per_class=2, teach=1, references=0)
    number = version(train_kit, answers_for(ids, truth))
    gate = threading.Event()
    blocker = train_kit.scheduler.submit("hold", lambda ctx: gate.wait(WAIT), train_kit.pid, {}, lane=LIGHT)
    first, again = current(train_kit, number), current(train_kit, number)  # the first one still waits
    gate.set()
    train_kit.scheduler.wait(blocker.id, WAIT)
    assert again.id == first.id
    events = read_events(train_kit.images.projects.path_of(train_kit.pid))
    assert [event["event"] for event in events].count("current") == 1


def test_two_calls_at_the_same_time_queue_one_apply_job(train_kit, monkeypatch):
    ids, truth = train_kit.populate(per_class=2, teach=1, references=0)
    number = version(train_kit, answers_for(ids, truth))
    scheduler = train_kit.scheduler
    gate = threading.Event()
    blocker = scheduler.submit("hold", lambda ctx: gate.wait(WAIT), train_kit.pid, {}, lane=LIGHT)
    meet = threading.Barrier(2, timeout=1)  # without the lock both calls look before either submits
    monkeypatch.setattr(scheduler, "find_active", partial(after_both, meet, scheduler.find_active))
    jobs = []
    calls = [threading.Thread(target=lambda: jobs.append(current(train_kit, number))) for _ in range(2)]
    for call in calls:
        call.start()
    for call in calls:
        call.join(WAIT)
    gate.set()
    scheduler.wait(blocker.id, WAIT)
    assert len(jobs) == 2 and jobs[0].id == jobs[1].id
    assert [job.kind for job in scheduler.list(train_kit.pid)].count(APPLY) == 1


def test_a_version_without_answers_becomes_current_without_a_job_and_an_unknown_one_is_refused(train_kit):
    assert current(train_kit, version(train_kit)) is None
    with pytest.raises(ModelNotFound):
        current(train_kit, 9)


def test_the_answers_are_not_written_when_another_version_became_current_or_on_a_cancel(train_kit):
    ids, truth = train_kit.populate(per_class=2, teach=0, references=0)
    first, second = version(train_kit, answers_for(ids, truth)), version(train_kit, answers_for(ids, truth))
    write_current(train_kit.images.projects.path_of(train_kit.pid), "classification", second)
    stale = run_apply(train_kit.images, train_kit.labels, train_kit.pid, "classification", first, Context())
    assert stale["suggested"] == 0
    stopped = run_apply(
        train_kit.images, train_kit.labels, train_kit.pid, "classification", second, Context(2)
    )
    assert stopped["cancelled"] is True and stopped["suggested"] < len(ids)


def test_a_new_current_version_leaves_no_suggestion_of_the_version_before_it(train_kit):
    ids, truth = train_kit.populate(per_class=3, teach=0, references=0)
    first = version(train_kit, answers_for(ids, truth))
    train_kit.scheduler.wait(current(train_kit, first).id, WAIT)
    later = {image: {**answer, "model": first + 1} for image, answer in answers_for(ids[:2], truth).items()}
    second = version(train_kit, later)
    done = train_kit.scheduler.wait(current(train_kit, second).id, WAIT)
    assert done.result["suggested"] == 2 and done.result["cleared"] == len(ids) - 2
    models = {
        item["model"] for image in ids for item in train_kit.labels.get(train_kit.pid, image).suggestions
    }
    assert models == {second}


def test_a_cancelled_apply_leaves_the_suggestions_of_the_current_version_only(train_kit):
    ids, truth = train_kit.populate(per_class=4, teach=0, references=0)
    first = version(train_kit, answers_for(ids, truth))
    train_kit.scheduler.wait(current(train_kit, first).id, WAIT)
    second = version(
        train_kit,
        {image: {**answer, "model": first + 1} for image, answer in answers_for(ids, truth).items()},
    )
    write_current(train_kit.images.projects.path_of(train_kit.pid), "classification", second)
    stopped = run_apply(
        train_kit.images, train_kit.labels, train_kit.pid, "classification", second, Context(3)
    )
    assert stopped["cancelled"] is True and 0 < stopped["suggested"] < len(ids)
    models = {
        item["model"] for image in ids for item in train_kit.labels.get(train_kit.pid, image).suggestions
    }
    assert models == {second}


def test_the_apply_job_is_made_again_after_a_restart(train_kit):
    ids, truth = train_kit.populate(per_class=2, teach=0, references=0)
    number = version(train_kit, answers_for(ids, truth))
    gate = threading.Event()
    blocker = train_kit.scheduler.submit("hold", lambda ctx: gate.wait(WAIT), train_kit.pid, {}, lane=LIGHT)
    job = current(train_kit, number)
    resume = read_queue(train_kit.scheduler.workspace.root / QUEUE_FILE)[0][job.id].resume
    assert resume == Resume(
        RESUME_APPLY, {"project_id": train_kit.pid, "annotation_type": "classification", "number": number}
    )
    again = submit_apply(train_kit.scheduler, train_kit.images, train_kit.labels, **resume.args)
    gate.set()
    train_kit.scheduler.wait(blocker.id, WAIT)
    assert again.id == job.id


def test_the_cleanup_is_skipped_when_another_version_became_current_while_writing(train_kit, monkeypatch):
    ids, truth = train_kit.populate(per_class=2, teach=0, references=0)
    first, second = version(train_kit, answers_for(ids, truth)), version(train_kit, answers_for(ids, truth))
    project = train_kit.images.projects.path_of(train_kit.pid)
    write_current(project, "classification", first)
    written = train_kit.labels.suggest_many

    def switch(*args, **kwargs):
        count = written(*args, **kwargs)
        write_current(project, "classification", second)
        return count

    monkeypatch.setattr(train_kit.labels, "suggest_many", switch)
    done = run_apply(train_kit.images, train_kit.labels, train_kit.pid, "classification", first, Context())
    assert (done["suggested"], done["cleared"]) == (len(ids), 0)


def test_the_prediction_of_masks_is_not_queued_without_a_family_or_a_device_or_when_it_is_refused(
    train_kit, monkeypatch
):
    def ask(families, devices):
        return predict_masks(
            train_kit.scheduler, train_kit.images, train_kit.labels, families, devices, train_kit.pid,
            "segmentation", 1,
        )  # fmt: skip

    assert ask(None, object()) is None and ask(object(), None) is None

    def refuse(*args):
        raise ModelNotFound(1)

    monkeypatch.setattr(promote, "submit_predict", refuse)
    assert ask(object(), object()) is None


def test_the_suggested_boxes_are_linked_into_tracks_once_the_answers_are_written(train_kit):
    number = version(train_kit, {"i1": {"boxes": [], "model": 1, "run": "j1"}})
    store = BoxLabels()
    done = run_apply(train_kit.images, store, train_kit.pid, "detection", number, Context())
    assert done["suggested"] == 1
    assert store.calls == [("suggest", 1), ("drop", "detection"), ("link", "detection")]
