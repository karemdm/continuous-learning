"""Learning again on its own never changes a label: the class, its provenance and ``rev`` stay as they were.

Only the suggestions of the images nobody labelled change (``Labels.suggest_many`` never touches a
labelled one).
"""

from continuous_learning.labeling.classes.records import LabelRecord

TYPE = "classification"


def fingerprint(record: LabelRecord):
    return (
        record.rev,
        record.image_classes,
        record.updated,
        record.reference,
        bool(record.image_classes) and record.suggestions,
    )


def test_an_automatic_learning_leaves_every_label_as_it_was(auto_kit):
    auto_kit.ready(every=5)
    auto_kit.label(5)
    ids = [record.id for record, _ in auto_kit.labels.list_images(auto_kit.pid, "all", 0, 10**6)[1]]
    labelled = {i for i in ids if auto_kit.labels.get(auto_kit.pid, i).image_classes}
    before = {i: fingerprint(auto_kit.labels.get(auto_kit.pid, i)) for i in ids}
    assert auto_kit.auto().check(auto_kit.pid, TYPE).state == "queued"
    (job,) = auto_kit.started()
    assert auto_kit.scheduler.wait(job.id, 60).state == "done"
    after = {i: fingerprint(auto_kit.labels.get(auto_kit.pid, i)) for i in ids}
    assert after == before and len(labelled) == 41
    assert any(auto_kit.labels.get(auto_kit.pid, i).suggestions for i in ids if i not in labelled)
