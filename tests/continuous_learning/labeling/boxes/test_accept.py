import pytest

from continuous_learning.core.errors_ml import NoSuggestion
from continuous_learning.core.storage import write_json
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.boxes.accept import (
    chosen,
    count_above,
    has_likely,
    job_kind,
    pending_pool,
    run_accept_likely,
    undo_accepted,
)
from continuous_learning.labeling.labels import Labels
from continuous_learning.projects.classes import Classes
from continuous_learning.projects.image_records import ImageRecord
from continuous_learning.projects.projects import Projects

SUGGESTED = [
    {"class": "c001", "bbox": [0.1, 0.1, 0.4, 0.4], "score": 0.9, "level": "likely"},
    {"class": "c002", "bbox": [0.5, 0.5, 0.4, 0.4], "score": 0.4, "level": "uncertain"},
]


class Context:
    def __init__(self, cancel_after=None):
        self.calls = 0
        self.cancel_after = cancel_after

    def progress(self, done, total):
        self.calls += 1

    def cancelled(self):
        return self.cancel_after is not None and self.calls >= self.cancel_after


@pytest.fixture
def kit(tmp_path):
    """Give the label store of a detection project with the suggested boxes written on three images."""
    with Workspace.open(tmp_path / "ws") as workspace:
        projects = Projects(workspace)
        images = Images(projects)
        labels = Labels(projects, images)
        project = projects.create("Boxes", types=["detection"])
        classes = Classes(projects, labels.count_class)
        classes.add(project.id, "Scratch", annotation_type="detection")
        classes.add(project.id, "Void", annotation_type="detection")
        pid = project.id
        ids = [f"{n:016x}" for n in range(1, 4)]
        records = {
            key: ImageRecord(key, f"{key}.jpg", (), ".jpg", "x", 10, 4, 3, "2026-01-01", "g") for key in ids
        }
        write_json(
            projects.path_of(pid) / "images.json",
            {"format_version": 1, "images": {key: item.to_json() for key, item in records.items()}},
        )
        yield from fill(labels, pid, ids)


def fill(labels, pid, ids):
    """Write the suggested boxes on the three images and hand the store over.

    Args:
        labels: the label store.
        pid: the project id.
        ids: the image ids.

    Yields:
        ``(labels, pid, ids)``.
    """
    for image_id in ids:
        labels.suggest_boxes_many(pid, [(image_id, {"boxes": SUGGESTED, "model": 2, "run": "j9"})])
    yield labels, pid, ids


def accepted(labels, pid, image_id):
    return list(labels.get(pid, image_id, annotation_type="detection").objects)


def test_the_likely_boxes_of_the_scope_are_accepted_as_a_batch_and_the_uncertain_ones_wait(kit):
    labels, pid, ids = kit
    result = run_accept_likely(labels, pid, "detection", ids[:2], False, Context())
    assert (result["accepted"], result["images"], result["skipped"], result["cancelled"]) == (2, 2, [], False)
    box = accepted(labels, pid, ids[0])[0]
    assert box["source"] == "accepted_batch" and not box.get("use_as_example")
    assert len(labels.get(pid, ids[0], annotation_type="detection").suggestions) == 1  # Uncertain stays
    assert accepted(labels, pid, ids[2]) == []  # outside the scope
    written = [(item["image_id"], item["rev"]) for item in result["written"]]
    back = undo_accepted(labels, pid, "detection", written)
    assert back == {"undone": 2, "skipped": []} and accepted(labels, pid, ids[0]) == []
    pending = labels.get(pid, ids[0], annotation_type="detection")
    assert len(pending.suggestions) == 2  # the Likely box is back


def test_the_images_marked_wrong_in_the_sample_are_left_out_and_stay_pending(kit):
    labels, pid, ids = kit
    result = run_accept_likely(labels, pid, "detection", None, False, Context(), leave_out={ids[1]})
    assert (result["accepted"], result["images"]) == (2, 2)
    assert accepted(labels, pid, ids[1]) == []
    assert len(labels.get(pid, ids[1], annotation_type="detection").suggestions) == 2  # still to review


def test_the_boxes_marked_right_in_the_sample_are_confirmed_and_the_rest_stay_batch_accepted(kit):
    labels, pid, ids = kit
    suggestions = labels.get(pid, ids[0], annotation_type="detection").suggestions
    likely = next(item["id"] for item in suggestions if item["level"] == "likely")
    checked = {(ids[0], likely, "j9")}
    result = run_accept_likely(labels, pid, "detection", None, True, Context(), checked=checked)
    box = accepted(labels, pid, ids[0])[0]
    assert box["source"] == "confirmed" and "use_as_example" not in box  # checked by a person: it teaches
    assert accepted(labels, pid, ids[1])[0]["source"] == "accepted_batch"
    written = [(item["image_id"], item["rev"]) for item in result["written"]]
    assert undo_accepted(labels, pid, "detection", written)["undone"] == 3
    assert accepted(labels, pid, ids[0]) == []


def test_the_images_whose_suggestions_a_newer_run_replaced_are_skipped_and_never_confirmed(kit):
    labels, pid, ids = kit
    newer = {"boxes": SUGGESTED, "model": 3, "run": "j10"}
    labels.suggest_boxes_many(pid, [(ids[0], newer)])
    likely = next(
        item["id"]
        for item in labels.get(pid, ids[0], annotation_type="detection").suggestions
        if item["level"] == "likely"
    )
    checked = {(ids[0], likely, "j9")}  # checked on the sample of the older run
    result = run_accept_likely(labels, pid, "detection", None, True, Context(), checked=checked, runs={"j9"})
    assert result["skipped"] == [{"image_id": ids[0], "code": "sample_changed"}] and result["images"] == 2
    assert accepted(labels, pid, ids[0]) == []  # the newer suggestion stays to review
    run_accept_likely(labels, pid, "detection", ids[:1], False, Context(), checked=checked)
    assert accepted(labels, pid, ids[0])[0]["source"] == "accepted_batch"  # another run: not checked


def test_the_explicit_opt_in_makes_the_boxes_examples(kit):
    labels, pid, ids = kit
    run_accept_likely(labels, pid, "detection", None, True, Context())
    assert accepted(labels, pid, ids[2])[0]["use_as_example"] is True


def test_an_image_that_cannot_be_written_is_skipped_and_the_others_go_on(kit):
    labels, pid, ids = kit
    original = labels.review
    calls = []

    def flaky(project_id, image_id, *args, **kwargs):
        calls.append(image_id)
        if image_id == ids[0]:
            raise NoSuggestion(image_id)
        return original(project_id, image_id, *args, **kwargs)

    labels.review = flaky
    result = run_accept_likely(labels, pid, "detection", None, False, Context())
    assert result["skipped"] == [{"image_id": ids[0], "code": "no_suggestion"}] and result["accepted"] == 2


def test_a_cancel_stops_between_two_images_and_keeps_what_was_written(kit):
    labels, pid, ids = kit
    result = run_accept_likely(labels, pid, "detection", None, False, Context(cancel_after=2))
    assert result["cancelled"] is True and 0 < result["images"] < 3


def test_the_likely_class_of_whole_images_is_accepted_as_a_batch(tmp_path):
    with Workspace.open(tmp_path / "ws") as workspace:
        projects = Projects(workspace)
        labels = Labels(projects, Images(projects))
        pid = projects.create("Flowers").id
        classes = Classes(projects, labels.count_class)
        classes.add(pid, "Rose")
        classes.add(pid, "Tulip")
        ids = [f"{n:016x}" for n in range(1, 4)]
        records = {
            key: ImageRecord(key, f"{key}.jpg", (), ".jpg", "x", 10, 4, 3, "2026-01-01", "g") for key in ids
        }
        write_json(
            projects.path_of(pid) / "images.json",
            {"format_version": 1, "images": {key: item.to_json() for key, item in records.items()}},
        )
        labels.suggest_many(
            pid,
            [
                (ids[0], {"class": "c001", "score": 0.9, "level": "likely", "model": 1, "run": "r1"}),
                (ids[1], {"class": "c002", "score": 0.4, "level": "uncertain", "model": 1, "run": "r1"}),
                (ids[2], {"class": "c002", "score": 0.8, "level": "likely", "model": 1, "run": "r1"}),
            ],
        )
        assert [image for image, _ in pending_pool(labels, pid, "classification", None)] == ids
        checked = {(ids[2], labels.get(pid, ids[2]).suggestions[0]["id"], "r1")}  # marked right in the sample
        done = run_accept_likely(labels, pid, "classification", None, False, Context(), checked=checked)
        assert (done["accepted"], done["images"], done["skipped"]) == (2, 2, [])
        assert labels.get(pid, ids[0]).class_label.source == "accepted_batch"
        assert labels.get(pid, ids[2]).class_label.source == "confirmed"
        assert labels.get(pid, ids[1]).class_label is None
        assert [item["image_id"] for item in done["written"]] == [ids[0], ids[2]]
        labels.set_class(pid, ids[2], "c001", rev=done["written"][1]["rev"])  # changed since: kept
        written = [(item["image_id"], item["rev"]) for item in done["written"]]
        back = undo_accepted(labels, pid, "classification", written)
        assert back == {"undone": 1, "skipped": [{"image_id": ids[2], "code": "label_conflict"}]}
        again = labels.get(pid, ids[0])
        assert again.class_label is None and again.suggestions  # pending review again
        assert labels.get(pid, ids[2]).class_label.class_id == "c001"
        assert job_kind("classification") == "class_accept_likely"
        assert (job_kind("detection"), job_kind("segmentation")) == (
            "box_accept_likely",
            "mask_accept_likely",
        )


def test_has_likely_looks_only_at_the_likely_suggestions_of_the_images_not_left_out():
    pool = [("a", ({"level": "uncertain"},)), ("b", ({"level": "likely"}, {"level": "unsure"}))]
    assert has_likely(pool) and not has_likely(pool, {"b"}) and not has_likely([])


def test_a_score_cutoff_accepts_the_uncertain_boxes_above_it_and_never_makes_examples(kit):
    labels, pid, ids = kit
    result = run_accept_likely(labels, pid, "detection", ids[:1], False, Context(), min_score=0.3)
    assert (result["accepted"], result["images"]) == (2, 1)
    boxes = accepted(labels, pid, ids[0])
    assert [box["source"] for box in boxes] == ["accepted_batch", "accepted_batch"]
    assert not any(box.get("use_as_example") for box in boxes)
    again = run_accept_likely(labels, pid, "detection", ids[1:2], False, Context(), min_score=0.5)
    assert again["accepted"] == 1


def test_chosen_picks_the_likely_ones_or_every_scored_one_from_the_cutoff():
    items = [{"level": "likely", "score": 0.9}, {"level": "uncertain", "score": 0.4}, {"level": "uncertain"}]
    assert chosen(items) == items[:1]
    assert chosen(items, 0.4) == items[:2] and chosen(items, 0.95) == [] and chosen(items, 0.0) == items[:2]
    assert chosen([{"level": "likely", "score": True}], 0.0) == []  # a flag is not a score


def test_count_above_counts_the_suggestions_and_their_images_and_has_likely_takes_the_cutoff():
    pool = [("a", ({"score": 0.2},)), ("b", ({"score": 0.6}, {"score": 0.3})), ("c", ())]
    assert count_above(pool, 0.3) == (2, 1) and count_above(pool, 0.1) == (3, 2)
    assert count_above(pool, 0.9) == (0, 0)
    assert has_likely(pool, min_score=0.5) and not has_likely(pool, {"b"}, 0.5)
