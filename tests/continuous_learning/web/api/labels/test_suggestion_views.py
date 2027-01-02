import pytest

from continuous_learning.core.errors_labels import InvalidRequest
from continuous_learning.core.errors_projects import DamagedFile, TypeNotAvailable
from continuous_learning.labeling.classes.records import LabelRecord
from continuous_learning.web.api.labels import suggestion_views
from continuous_learning.web.api.labels.suggestion_schemas import ReviewOpIn, ReviewSet
from continuous_learning.web.api.labels.suggestion_views import (
    ANOMALY_THRESHOLD,
    SCOPE_TYPES,
    anomaly_threshold,
    box_suggestion_out,
    edited_size,
    likely_from_of,
    scope_pool,
    shown_score,
    top_out,
)

CARDS = {
    1: {"levels": {"threshold": 2.4}},
    2: {"levels": {"threshold": None}},
    3: {},
    5: {"levels": {"likely_from": 0.62}},
    6: {"levels": {"likely_from": True}},
    7: {"levels": {"likely_from": 3.0}},
}


def fake_card(project_dir, number):
    """Read a card of ``CARDS``; a number not there is damaged."""
    if number not in CARDS:
        raise DamagedFile(project_dir)
    return CARDS[number]


def test_the_scope_is_the_types_of_boxes_shapes_and_classes_of_the_image():
    assert SCOPE_TYPES == {"detection", "segmentation", "classification", "anomaly"}


def test_a_pool_refuses_a_type_without_suggestions_to_review_and_a_job_without_a_task():
    with pytest.raises(TypeNotAvailable):
        scope_pool(None, None, "p0001", "nothing", None, None)
    with pytest.raises(InvalidRequest):
        scope_pool(None, None, "p0001", "detection", None, 1)


def test_no_edited_pixels_mean_no_size():
    body = ReviewSet(rev=1, ops=[ReviewOpIn(id="s1", action="accept")])
    assert edited_size(None, "p0001", "a" * 16, "segmentation", body) is None


def test_the_shown_score_is_the_one_of_the_first_class():
    ranked = [{"class": "a", "score": 0.82}, {"class": "b", "score": 0.1}]
    assert shown_score({"top": ranked}, None) == 0.82
    assert shown_score({"top": ranked, "classes": [{"class": "b", "score": 0.6}]}, None) == 0.6
    assert shown_score({"top": ranked, "classes": []}, None) is None  # "none of these" has no class to score
    assert shown_score({"top": []}, None) is None


def test_the_shown_anomaly_score_is_how_different_from_normal_the_image_is():
    abnormal = [{"class": "d", "score": 0.73}, {"class": "n", "score": 0.27}]
    assert shown_score({"top": abnormal}, "n") == 0.73
    assert shown_score({"top": abnormal[::-1]}, "n") == 0.73  # a Normal suggestion says the same distance
    assert shown_score({"top": [{"class": "n", "score": 0.7}]}, "n") == 0.3  # every defect class rejected
    assert shown_score({"top": []}, "n") is None


def test_an_anomaly_version_has_a_threshold_on_the_shown_scale_only_with_one(monkeypatch, tmp_path):
    monkeypatch.setattr(suggestion_views, "read_card", fake_card)
    assert anomaly_threshold(tmp_path, 1) == ANOMALY_THRESHOLD == 0.5
    assert [anomaly_threshold(tmp_path, number) for number in (2, 3, 4, None)] == [None] * 4


def test_likely_starts_at_the_score_of_the_card_only_when_it_is_one(monkeypatch, tmp_path):
    monkeypatch.setattr(suggestion_views, "read_card", fake_card)
    assert likely_from_of(tmp_path, 5) == 0.62
    assert [likely_from_of(tmp_path, number) for number in (1, 3, 4, 6, 7, None)] == [None] * 6


def test_the_classes_of_an_image_kept_to_measure_lose_their_scores():
    ranked = [{"class": "a", "score": 0.82}]
    assert [item.score for item in top_out(ranked, False)] == [0.82]
    assert [(item.class_id, item.score) for item in top_out(ranked, True)] == [("a", None)]


def test_a_suggested_box_on_a_frame_of_a_video_gives_its_track():
    guess = {
        "id": "s1",
        "kind": "box",
        "class": "c1",
        "bbox": [0.1, 0.1, 0.2, 0.2],
        "score": 0.6,
        "level": "likely",
    }
    record = LabelRecord("i1", suggestions=({**guess, "track": 4}, {**guess, "id": "s2"}))
    assert [item.track for item in box_suggestion_out(record).boxes] == [4, None]


def test_each_suggested_box_gives_its_own_run():
    guess = {"kind": "box", "class": "c1", "bbox": [0.1, 0.1, 0.2, 0.2], "score": 0.6, "level": "uncertain"}
    boxes = ({**guess, "id": "s2", "run": "j10"}, {**guess, "id": "s1", "run": "j9"})
    record = LabelRecord("i1", suggestions=boxes)
    assert [item.run for item in box_suggestion_out(record).boxes] == ["j10", "j9"]
