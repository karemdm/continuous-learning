"""Learning again on its own never replaces a pinned version: it pauses and ``current.json`` stays."""

from continuous_learning.ml.models import list_cards
from continuous_learning.ml.versions import current_path, read_answers, write_current

TYPE = "classification"


def test_a_pinned_version_pauses_it_and_nothing_of_it_changes(auto_kit):
    auto_kit.ready(every=5)
    write_current(auto_kit.project_dir, TYPE, 1)
    pinned = current_path(auto_kit.project_dir).read_bytes()
    answers = read_answers(auto_kit.project_dir, 1)
    suggestions = {
        image_id: auto_kit.labels.get(auto_kit.pid, image_id).suggestions for image_id, _ in auto_kit.pool
    }
    auto_kit.label(15)
    for _ in range(3):
        assert auto_kit.auto().check(auto_kit.pid, TYPE).state == "pinned"
    assert auto_kit.started() == []
    assert current_path(auto_kit.project_dir).read_bytes() == pinned
    assert read_answers(auto_kit.project_dir, 1) == answers
    assert len(list_cards(auto_kit.project_dir, TYPE)) == 1
    assert {
        image_id: auto_kit.labels.get(auto_kit.pid, image_id).suggestions for image_id, _ in auto_kit.pool
    } == {image_id: suggestions[image_id] for image_id, _ in auto_kit.pool}


def test_an_automatic_version_never_makes_itself_current(auto_kit):
    auto_kit.ready(every=5)
    auto_kit.label(5)
    assert auto_kit.auto().check(auto_kit.pid, TYPE).state == "queued"
    (job,) = auto_kit.started()
    assert auto_kit.scheduler.wait(job.id, 60).state == "done"
    assert not current_path(auto_kit.project_dir).exists()
