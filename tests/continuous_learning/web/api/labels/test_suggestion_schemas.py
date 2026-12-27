import pytest
from pydantic import ValidationError

from continuous_learning.web.api.labels import labels_schemas
from continuous_learning.web.api.labels.suggestion_schemas import ClearOut, ForgetIn, ReviewOpIn, ReviewSet


def test_an_answer_takes_a_known_action_only():
    assert ReviewOpIn(id="s1", action="accept").class_id is None
    with pytest.raises(ValidationError):
        ReviewOpIn(id="s1", action="shout")


def test_a_review_needs_at_least_one_answer_and_a_revision():
    assert not ReviewSet(rev=1, ops=[ReviewOpIn(id="s1", action="reject")]).batch
    with pytest.raises(ValidationError):
        ReviewSet(rev=1, ops=[])
    with pytest.raises(ValidationError):
        ReviewSet(rev=-1, ops=[ReviewOpIn(id="s1", action="reject")])


def test_forgetting_a_rejection_names_the_class_or_none_for_none_of_these():
    assert not ForgetIn(rev=0, class_id="c001").restore
    assert ForgetIn(rev=0).class_id is None
    with pytest.raises(ValidationError):
        ForgetIn(rev=0, class_id="")


def test_clearing_answers_the_images_that_lost_a_suggestion():
    assert ClearOut(cleared=3).model_dump() == {"cleared": 3}


def test_the_pngs_of_a_review_are_limited_together(monkeypatch):
    monkeypatch.setattr(labels_schemas, "PNG_TOTAL_TEXT_MAX", 10)
    op = {"id": "s1", "action": "correct", "class_id": "c001", "png": "A" * 6}
    assert len(ReviewSet(rev=0, ops=[op]).ops) == 1
    with pytest.raises(ValidationError, match="together"):
        ReviewSet(rev=0, ops=[op, {**op, "id": "s2"}])
