import pytest

from continuous_learning.core.errors_labels import AbsentHasBoxes, InvalidRequest
from continuous_learning.core.errors_ml import NoSuggestion, NothingToUndo
from continuous_learning.labeling.boxes.review import (
    box_iou,
    box_suggestions,
    checked_by,
    contradicting,
    kept_track,
    live_guess,
    model_of,
    rejection,
    review_boxes,
    review_many,
    undo_boxes,
    used_suggestion_ids,
    with_model_boxes,
    with_text_boxes,
    without_rejected,
)
from continuous_learning.labeling.classes.review import ReviewOp
from continuous_learning.labeling.review import AnswerBlock

STAMP = "2026-12-01T10:00:00+00:00"
LATER = "2026-12-01T10:05:00+00:00"


def guesses():
    return box_suggestions(
        [
            {"class": "c1", "bbox": [0.1, 0.1, 0.2, 0.2], "score": 0.9, "level": "likely"},
            {"class": "c2", "bbox": [0.5, 0.5, 0.2, 0.2], "score": 0.4, "level": "uncertain"},
            {"class": "c1", "bbox": [0.6, 0.1, 0.2, 0.2], "score": 0.6, "level": "uncertain"},
        ],
        3,
        "j7",
    )


def block(**changes):
    base = {
        "objects": ({"id": "o1", "kind": "box", "class": "c1", "bbox": [0, 0, 0.1, 0.1], "source": "human"},),
        "suggestions": guesses(),
        "rejected_suggestions": (),
        "absent": (),
    }
    return AnswerBlock(**{**base, **changes})


def test_suggestions_are_ordered_uncertain_first_then_by_score_with_ids_in_that_order():
    found = guesses()
    assert [(item["id"], item["level"], item["score"]) for item in found] == [
        ("s1", "uncertain", 0.6),
        ("s2", "uncertain", 0.4),
        ("s3", "likely", 0.9),
    ]
    assert found[0] == {
        "id": "s1",
        "kind": "box",
        "class": "c1",
        "bbox": [0.6, 0.1, 0.2, 0.2],
        "score": 0.6,
        "level": "uncertain",
        "model": 3,
        "run": "j7",
    }


def test_accept_adds_a_confirmed_box_with_from_and_removes_the_suggestion():
    after, updated = review_boxes(block(), ReviewOp("s3", "accept"), False, STAMP)
    added = after.objects[-1]
    assert added["id"] == "o2" and added["source"] == "confirmed" and added["class"] == "c1"
    assert added["bbox"] == [0.1, 0.1, 0.2, 0.2] and "via" not in added
    assert added["from"] == {
        "model": 3,
        "run": "j7",
        "level": "likely",
        "class": "c1",
        "score": 0.9,
        "bbox": [0.1, 0.1, 0.2, 0.2],
        "suggestion": "s3",
    }
    assert [item["id"] for item in after.suggestions] == ["s1", "s2"]
    assert updated == {"by": "confirmed", "at": STAMP, "via": "accept", "suggestion": "s3"}


def test_batch_accept_is_accepted_batch():
    after, updated = review_boxes(block(), ReviewOp("s1", "accept"), True, STAMP)
    assert after.objects[-1]["source"] == "accepted_batch" and after.objects[-1]["via"] == "batch"
    assert updated["by"] == "accepted_batch"


def test_an_accepted_suggestion_keeps_its_track_unless_the_frame_already_holds_it():
    tracked = tuple({**item, "track": 5} if item["id"] == "s3" else item for item in guesses())
    after, _updated = review_boxes(block(suggestions=tracked), ReviewOp("s3", "accept"), True, STAMP)
    assert (after.objects[-1]["track"], after.objects[-1]["source"]) == (5, "accepted_batch")
    held = ({"id": "o1", "kind": "box", "class": "c1", "bbox": [0, 0, 0.1, 0.1], "track": 5},)
    assert kept_track(tracked[2], held) is None and kept_track(guesses()[0], ()) is None
    after, _updated = review_boxes(
        block(objects=held, suggestions=tracked), ReviewOp("s3", "accept"), False, STAMP
    )
    assert "track" not in after.objects[-1]


def test_correct_changes_the_class_and_keeps_what_was_suggested():
    after, updated = review_boxes(block(), ReviewOp("s2", "correct", "c1"), False, STAMP)
    added = after.objects[-1]
    assert (added["class"], added["source"], added["from"]["class"]) == ("c1", "corrected", "c2")
    assert updated["via"] == "correct"


def test_reject_keeps_the_suggestion_apart_and_never_adds_a_box():
    after, updated = review_boxes(block(), ReviewOp("s2", "reject"), False, STAMP)
    assert len(after.objects) == 1
    assert (
        after.rejected_suggestions[0]["id"] == "s2" and after.rejected_suggestions[0]["rejected_at"] == STAMP
    )
    assert updated == {"by": "human", "at": STAMP, "via": "reject", "suggestion": "s2"}


def test_a_moved_box_is_accepted_as_corrected_in_one_answer_with_what_was_suggested():
    moved = (0.62, 0.12, 0.2, 0.2)
    after, updated = review_boxes(block(), ReviewOp("s1", "accept", None, moved), False, STAMP)
    added = after.objects[-1]
    assert (added["class"], added["source"], added["bbox"]) == ("c1", "corrected", list(moved))
    assert added["from"]["suggestion"] == "s1" and updated["via"] == "accept"
    same, _ = review_boxes(block(), ReviewOp("s1", "accept", None, (0.6, 0.1, 0.2, 0.2)), False, STAMP)
    assert same.objects[-1]["source"] == "confirmed"


def test_a_moved_box_may_change_the_class_too():
    after, _ = review_boxes(block(), ReviewOp("s2", "correct", "c1", (0.9, 0.9, 0.1, 0.1)), False, STAMP)
    added = after.objects[-1]
    assert (added["class"], added["source"], added["bbox"]) == ("c1", "corrected", [0.9, 0.9, 0.1, 0.1])
    kept, _ = review_boxes(block(), ReviewOp("s2", "correct", None, (0.4, 0.4, 0.2, 0.2)), False, STAMP)
    assert kept.objects[-1]["class"] == "c2"


@pytest.mark.parametrize(
    ("op", "batch"),
    [
        (ReviewOp("s1", "accept", None, (0.1, 0.1, 0.2, 0.2)), True),
        (ReviewOp("s1", "reject", None, (0.1, 0.1, 0.2, 0.2)), False),
    ],
)
def test_a_box_with_a_batch_or_a_reject_is_refused(op, batch):
    with pytest.raises(InvalidRequest):
        review_boxes(block(), op, batch, STAMP)


@pytest.mark.parametrize(
    ("op", "batch", "error"),
    [
        (ReviewOp("s1", "undo"), False, InvalidRequest),
        (ReviewOp("s1", "reject"), True, InvalidRequest),
        (ReviewOp("s9", "accept"), False, NoSuggestion),
        (ReviewOp("s1", "correct"), False, InvalidRequest),
        (ReviewOp("s1", "correct", "c1"), False, InvalidRequest),
    ],
)
def test_wrong_answers_are_refused(op, batch, error):
    with pytest.raises(error):
        review_boxes(block(), op, batch, STAMP)


def test_a_suggestion_of_another_kind_is_not_a_box_to_review():
    with pytest.raises(NoSuggestion):
        review_boxes(
            block(suggestions=({"id": "s1", "kind": "class", "class": "c1"},)),
            ReviewOp("s1", "accept"),
            False,
            STAMP,
        )


def test_a_box_of_a_class_marked_absent_is_refused():
    with pytest.raises(AbsentHasBoxes):
        review_boxes(block(absent=("c1",)), ReviewOp("s1", "accept"), False, STAMP)


def test_undo_of_an_accept_removes_the_box_and_gives_the_suggestion_back():
    start = block()
    after, updated = review_boxes(start, ReviewOp("s3", "accept"), False, STAMP)
    back, undone = undo_boxes(after, updated, LATER)
    assert back.objects == start.objects
    assert back.suggestions == start.suggestions
    assert undone == {"by": "human", "at": LATER, "via": "undo"}


def test_undo_of_a_reject_gives_the_suggestion_back():
    start = block()
    after, updated = review_boxes(start, ReviewOp("s1", "reject"), False, STAMP)
    back, _ = undo_boxes(after, updated, LATER)
    assert back.suggestions == start.suggestions and back.rejected_suggestions == ()


@pytest.mark.parametrize(
    "updated",
    [
        None,
        {"via": "click"},
        {"via": "accept"},
        {"via": "reject", "suggestion": "s9"},
        {"via": "accept", "suggestion": "s9"},
    ],
)
def test_undo_needs_a_review_whose_box_is_still_there(updated):
    with pytest.raises(NothingToUndo):
        undo_boxes(block(), updated, LATER)


def test_a_batch_accept_keeps_the_explicit_example_flag_only_when_asked():
    plain, _ = review_boxes(block(), ReviewOp("s3", "accept"), True, STAMP)
    assert "use_as_example" not in plain.objects[-1] and plain.objects[-1]["source"] == "accepted_batch"
    flagged, _ = review_boxes(block(), ReviewOp("s3", "accept"), True, STAMP, True)
    assert flagged.objects[-1]["use_as_example"] is True
    with pytest.raises(InvalidRequest):
        review_boxes(block(), ReviewOp("s3", "accept"), False, STAMP, True)


def test_several_answers_are_one_write_and_one_undo():
    ops = [ReviewOp("s3", "accept"), ReviewOp("s1", "accept")]
    after, updated = review_many(block(), ops, True, STAMP)
    assert [item["id"] for item in after.suggestions] == ["s2"]
    assert [item["source"] for item in after.objects[1:]] == ["accepted_batch"] * 2
    assert (updated["via"], updated["suggestion"], updated["suggestions"]) == ("accept", "s3", ["s3", "s1"])
    back, said = undo_boxes(after, updated, LATER)
    assert [item["id"] for item in back.suggestions] == ["s1", "s2", "s3"] and len(back.objects) == 1
    assert said["via"] == "undo"
    single, one = review_many(block(), [ReviewOp("s2", "reject")], False, STAMP)
    assert "suggestions" not in one and single.rejected_suggestions[0]["id"] == "s2"


def test_several_answers_must_be_the_same_action_on_different_boxes():
    with pytest.raises(InvalidRequest):
        review_many(block(), [], False, STAMP)
    with pytest.raises(InvalidRequest):
        review_many(block(), [ReviewOp("s1", "accept"), ReviewOp("s2", "reject")], False, STAMP)
    with pytest.raises(InvalidRequest):
        review_many(block(), [ReviewOp("s1", "accept"), ReviewOp("s1", "accept")], False, STAMP)
    with pytest.raises(NoSuggestion):
        review_many(block(), [ReviewOp("s1", "accept"), ReviewOp("s9", "accept")], False, STAMP)


def test_box_iou_is_the_overlap_over_the_union_and_zero_without_area():
    assert box_iou([0, 0, 0.5, 0.5], [0, 0, 0.5, 0.5]) == 1.0
    assert box_iou([0, 0, 0.5, 0.5], [0.25, 0, 0.5, 0.5]) == pytest.approx(1 / 3)
    assert box_iou([0, 0, 0.2, 0.2], [0.5, 0.5, 0.2, 0.2]) == 0.0
    assert box_iou([0, 0, 0, 0], [0, 0, 0, 0]) == 0.0


def test_a_box_that_repeats_a_standing_rejection_of_its_class_is_left_out():
    rejected = (
        {"kind": "box", "class": "c1", "bbox": [0.1, 0.1, 0.2, 0.2], "rejected_at": STAMP},
        {"kind": "box", "class": "c2", "bbox": [0.5, 0.5, 0.2, 0.2], "forgotten_at": LATER},
        {"kind": "class", "class": "c1"},
    )
    boxes = [
        {"class": "c1", "bbox": [0.11, 0.1, 0.2, 0.2]},  # repeats the first rejection
        {"class": "c2", "bbox": [0.1, 0.1, 0.2, 0.2]},  # same place, another class
        {"class": "c2", "bbox": [0.5, 0.5, 0.2, 0.2]},  # its rejection was forgotten
        {"class": "c1", "bbox": [0.6, 0.6, 0.2, 0.2]},  # elsewhere
    ]
    assert without_rejected(boxes, rejected) == boxes[1:]
    assert without_rejected(boxes, ()) == boxes


def test_undo_of_a_moved_accept_gives_back_the_box_the_model_made():
    start = block()
    moved = (0.62, 0.12, 0.2, 0.2)
    after, updated = review_boxes(start, ReviewOp("s1", "accept", None, moved), False, STAMP)
    back, _ = undo_boxes(after, updated, LATER)
    assert back.suggestions == start.suggestions
    old = dict(
        after.objects[-1], **{"from": {k: v for k, v in after.objects[-1]["from"].items() if k != "bbox"}}
    )
    legacy, _ = undo_boxes(AnswerBlock((*after.objects[:-1], old), after.suggestions, (), ()), updated, LATER)
    assert [item["bbox"] for item in legacy.suggestions if item["id"] == "s1"] == [list(moved)]


def checks():
    return box_suggestions(
        [
            {"class": "c1", "bbox": [0.1, 0.1, 0.2, 0.2], "score": 0.9, "level": "likely"},
            {"class": "c2", "bbox": [0.5, 0.5, 0.2, 0.2], "score": 0.8, "level": "likely"},
        ],
        4,
        "j9",
        check=True,
    )


def test_a_check_is_a_box_suggestion_with_the_check_flag():
    assert all(item["check"] is True for item in checks())
    assert "check" not in guesses()[0]


def test_only_the_boxes_that_contradict_a_mark_are_checks():
    boxes = [{"class": "c1"}, {"class": "c2"}]
    assert contradicting(boxes, True, ()) == boxes
    assert contradicting(boxes, False, ("c2",)) == [{"class": "c2"}]
    assert contradicting(boxes, False, ()) == []


def test_a_rejected_check_of_a_version_stops_that_version_only():
    rejected = ({**checks()[0], "rejected_at": STAMP},)
    assert checked_by(rejected, 4) and not checked_by(rejected, 5)
    assert not checked_by(({**guesses()[0], "rejected_at": STAMP},), 3)


def test_accepting_a_check_takes_off_the_no_object_marks_and_the_undo_puts_them_back():
    marked = AnswerBlock(
        objects=(), suggestions=checks(), rejected_suggestions=(), absent=("c1", "c3"), complete=True
    )
    after, updated = review_boxes(marked, ReviewOp("s1", "accept"), False, STAMP)
    assert after.complete is False and after.absent == ("c3",)
    assert after.objects[0]["class"] == "c1" and after.objects[0]["from"]["check"] is True
    assert updated["unmarked"] == {"complete": True, "absent": ["c1"]}
    back, _ = undo_boxes(after, updated, LATER)
    assert back.complete is True and set(back.absent) == {"c1", "c3"}
    assert back.objects == () and back.suggestions[0]["check"] is True


def test_rejecting_a_check_keeps_the_marks():
    marked = AnswerBlock(objects=(), suggestions=checks(), rejected_suggestions=(), complete=True)
    after, updated = review_boxes(marked, ReviewOp("s2", "reject"), False, STAMP)
    assert after.complete is True and after.objects == () and "unmarked" not in updated
    assert after.rejected_suggestions[0]["check"] is True


def test_accepting_several_checks_at_once_keeps_every_mark_it_took_off():
    marked = AnswerBlock(objects=(), suggestions=checks(), rejected_suggestions=(), complete=True)
    ops = [ReviewOp("s1", "accept"), ReviewOp("s2", "accept")]
    after, updated = review_many(marked, ops, True, STAMP)
    assert after.complete is False and len(after.objects) == 2
    assert updated["unmarked"] == {"complete": True, "absent": []}
    back, _ = undo_boxes(after, updated, LATER)
    assert back.complete is True and len(back.suggestions) == 2


def test_live_guess_gives_the_suggestion_of_the_kinds_or_raises():
    block = AnswerBlock((), ({"id": "s1", "kind": "box"}, {"id": "s2", "kind": "mask"}), ())
    assert live_guess(block, "s1", ("box",)) is block.suggestions[0]
    with pytest.raises(NoSuggestion):
        live_guess(block, "s2", ("box",))


def test_a_rejection_moves_the_suggestion_to_the_rejected_ones():
    block = AnswerBlock((), ({"id": "s1", "kind": "box"},), ())
    after, updated = rejection(block, block.suggestions[0], "s1", "2026-12-08T10:00:00+00:00")
    assert after.suggestions == ()
    assert after.rejected_suggestions[0]["rejected_at"] == "2026-12-08T10:00:00+00:00"
    assert updated == {"by": "human", "at": "2026-12-08T10:00:00+00:00", "via": "reject", "suggestion": "s1"}


PROMPT = {"component": "owlv2", "variant": "base", "text": "a cat"}


def test_a_box_found_from_a_text_keeps_no_version_and_its_prompt_up_to_the_accepted_box():
    found = box_suggestions(
        [{"class": "c1", "bbox": [0.1, 0.1, 0.2, 0.2], "score": 0.3, "level": "uncertain", "prompt": PROMPT}],
        None,
        "j8",
    )
    assert found[0]["model"] is None and found[0]["prompt"] == PROMPT
    after, _updated = review_boxes(block(suggestions=found), ReviewOp("s1", "accept"), True, STAMP)
    added = after.objects[-1]
    assert added["source"] == "accepted_batch" and added["from"]["prompt"] == PROMPT
    assert added["from"]["model"] is None and added["from"]["score"] == 0.3


def test_model_of_reads_the_version_or_none():
    assert model_of({"model": 4}) == 4 and model_of({"model": None}) is None and model_of({}) is None


def test_boxes_from_a_text_keep_the_version_and_take_ids_never_used():
    prompt = {"component": "owlv2", "variant": "base", "text": "a dent"}
    earlier = {
        "class": "c2",
        "bbox": [0.0, 0.0, 0.1, 0.1],
        "score": 0.2,
        "level": "uncertain",
        "prompt": prompt,
    }
    texts = box_suggestions([earlier, {**earlier, "class": "c3"}], None, "j1")
    current = (*guesses(), {**texts[0], "id": "s4"}, {**texts[1], "id": "s5"})
    found = box_suggestions([{**earlier, "bbox": [0.6, 0.6, 0.1, 0.1], "score": 0.3}], None, "j2")
    merged = with_text_boxes(current, found, used_suggestion_ids(current, [], []))
    assert [(item["id"], item["class"], item["run"]) for item in merged] == [
        ("s1", "c1", "j7"),
        ("s2", "c2", "j7"),
        ("s6", "c2", "j2"),
        ("s5", "c3", "j1"),
        ("s3", "c1", "j7"),
    ]


def test_the_used_ids_count_the_rejected_suggestions_and_the_boxes_made_from_one():
    objects = [{"id": "o1", "from": {"suggestion": "s5"}}, {"id": "o2", "from": None}]
    assert used_suggestion_ids(guesses(), [{"id": "s7"}], objects) == {"s1", "s2", "s3", "s5", "s7"}


def test_a_version_suggesting_again_keeps_the_boxes_from_a_text_and_takes_ids_never_used():
    texts = box_suggestions(
        [{"class": "c2", "bbox": [0.0, 0.0, 0.1, 0.1], "score": 0.2, "level": "uncertain", "prompt": PROMPT}],
        None,
        "j1",
    )
    current = (*guesses(), {**texts[0], "id": "s4"})
    found = box_suggestions(
        [{"class": "c1", "bbox": [0.3, 0.3, 0.2, 0.2], "score": 0.5, "level": "uncertain"}], 4, "j9"
    )
    merged = with_model_boxes(current, found, {"s1"})
    assert [(item["id"], item["model"], item["run"]) for item in merged] == [
        ("s2", 4, "j9"),
        ("s4", None, "j1"),
    ]
    assert with_model_boxes(guesses(), found, {"s1"}) == found


def test_undo_of_an_accepted_box_from_a_text_gives_back_its_prompt():
    found = box_suggestions(
        [{"class": "c1", "bbox": [0.1, 0.1, 0.2, 0.2], "score": 0.3, "level": "uncertain", "prompt": PROMPT}],
        None,
        "j8",
    )
    start = block(suggestions=found)
    after, updated = review_boxes(start, ReviewOp("s1", "accept"), False, STAMP)
    back, _undone = undo_boxes(after, updated, LATER)
    assert back.suggestions == start.suggestions
