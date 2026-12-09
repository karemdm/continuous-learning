import pytest

from continuous_learning.core.errors_ml import NothingToUndo
from continuous_learning.labeling.review import (
    AnswerBlock,
    restore_suggestion,
    seen_origin,
    suggestion_rank,
    withdraw_rejection,
)


def test_suggestions_rank_uncertain_first_then_the_best_score():
    assert suggestion_rank({"level": "uncertain", "score": 0.4}) == (0, -0.4)
    assert suggestion_rank({"level": "likely", "score": 0.9}) == (1, -0.9)
    assert suggestion_rank({"level": "other", "score": None}) == (2, -0.0)


def test_seen_origin_keeps_what_the_person_saw():
    guess = {"id": "s1", "model": 3, "run": "j7", "level": "likely", "class": "c1", "score": 0.8, "bbox": [0]}
    assert list(seen_origin(guess)) == ["model", "run", "level", "class", "score"]
    assert seen_origin(guess)["run"] == "j7"


def test_restore_suggestion_sorts_it_in_and_can_replace_the_objects():
    block = AnswerBlock(({"id": "o1"},), ({"id": "s1", "level": "likely", "score": 0.9},), ())
    back = {"id": "s2", "level": "uncertain", "score": 0.1}
    assert [item["id"] for item in restore_suggestion(block, back).suggestions] == ["s2", "s1"]
    assert restore_suggestion(block, back).objects == block.objects
    assert restore_suggestion(block, back, []).objects == ()


def test_withdraw_rejection_brings_the_suggestion_back_without_the_stamp():
    block = AnswerBlock((), (), ({"id": "s1", "level": "likely", "rejected_at": "t"},))
    after = withdraw_rejection(block, "s1")
    assert after.rejected_suggestions == () and after.suggestions == ({"id": "s1", "level": "likely"},)


def test_withdraw_rejection_fails_when_it_is_gone():
    with pytest.raises(NothingToUndo):
        withdraw_rejection(AnswerBlock((), (), ()), "s1")
