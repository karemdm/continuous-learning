"""Learning again on its own never replaces a pinned version: ``current.json`` and its suggestions stay."""

from continuous_learning.ml.versions.models import list_cards
from continuous_learning.ml.versions.versions import current_path, read_answers, write_current

TYPE = "classification"


def suggestions_of(kit):
    return {image_id: kit.labels.get(kit.pid, image_id).suggestions for image_id, _ in kit.pool}


def test_an_older_pinned_version_pauses_it_and_nothing_of_it_changes(auto_kit):
    auto_kit.ready(every=5)
    auto_kit.label(10)
    assert auto_kit.learn().state == "done"  # version 2, newer than the one a person pins
    write_current(auto_kit.project_dir, TYPE, 1)
    pinned = current_path(auto_kit.project_dir).read_bytes()
    answers = read_answers(auto_kit.project_dir, 1)
    auto_kit.label(15)
    before = suggestions_of(auto_kit)
    for _ in range(3):
        assert auto_kit.auto().check(auto_kit.pid, TYPE).state == "pinned"
    assert auto_kit.started() == []
    assert current_path(auto_kit.project_dir).read_bytes() == pinned
    assert read_answers(auto_kit.project_dir, 1) == answers
    assert len(list_cards(auto_kit.project_dir, TYPE)) == 2
    assert suggestions_of(auto_kit) == before


def test_an_automatic_version_next_to_the_pinned_newest_leaves_the_pin_and_the_suggestions(auto_kit):
    auto_kit.ready(every=5)
    write_current(auto_kit.project_dir, TYPE, 1)
    pinned = current_path(auto_kit.project_dir).read_bytes()
    answers = read_answers(auto_kit.project_dir, 1)
    before = suggestions_of(auto_kit)
    auto_kit.label(6)
    assert auto_kit.auto().check(auto_kit.pid, TYPE).state in ("queued", "running")
    (job,) = auto_kit.started()
    assert auto_kit.scheduler.wait(job.id, 60).state == "done"
    assert len(list_cards(auto_kit.project_dir, TYPE)) == 2
    assert current_path(auto_kit.project_dir).read_bytes() == pinned
    assert read_answers(auto_kit.project_dir, 1) == answers
    for image_id, kept in before.items():  # the labels written meanwhile left their own images
        record = auto_kit.labels.get(auto_kit.pid, image_id)
        assert record.class_label is not None or record.suggestions == kept


def test_an_automatic_version_never_makes_itself_current(auto_kit):
    auto_kit.ready(every=5)
    auto_kit.label(5)
    assert auto_kit.auto().check(auto_kit.pid, TYPE).state == "queued"
    (job,) = auto_kit.started()
    assert auto_kit.scheduler.wait(job.id, 60).state == "done"
    assert not current_path(auto_kit.project_dir).exists()
