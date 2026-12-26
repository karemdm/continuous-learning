"""Learning again on its own never reads the reference: it counts only the examples of a person.

The trigger counts the support (labels a person made, corrected or confirmed); a reference label, which is
kept aside to measure, neither starts a learning nor enters the examples of the version it makes.
"""

from continuous_learning.labeling.classes.summaries import ClassImport
from continuous_learning.ml.versions.models import read_support

TYPE = "classification"


def test_reference_labels_do_not_count_and_never_start_a_learning(auto_kit):
    auto_kit.ready(every=5)
    for image_id, kind in auto_kit.pool[:12]:
        auto_kit.labels.import_references(
            auto_kit.pid, [ClassImport(image_id, auto_kit.class_ids[kind])], "measure_some"
        )
    result = auto_kit.auto().check(auto_kit.pid, TYPE)
    assert (result.state, result.count, result.support) == ("counting", 0, 36)
    assert auto_kit.started() == []


def test_an_automatic_version_learns_from_no_reference_image(auto_kit):
    auto_kit.ready(every=5)
    kept = [image_id for image_id, _ in auto_kit.pool[:6]]
    for image_id, kind in auto_kit.pool[:6]:
        auto_kit.labels.import_references(
            auto_kit.pid, [ClassImport(image_id, auto_kit.class_ids[kind])], "measure_some"
        )
    auto_kit.pool = auto_kit.pool[6:]
    auto_kit.label(5)
    assert auto_kit.auto().check(auto_kit.pid, TYPE).state == "queued"
    (job,) = auto_kit.started()
    assert auto_kit.scheduler.wait(job.id, 60).state == "done"
    assert not set(kept) & set(read_support(auto_kit.project_dir, 2))
