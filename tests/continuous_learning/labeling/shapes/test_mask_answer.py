import numpy as np
import pytest

from continuous_learning.core.errors_labels import AbsentHasShapes, InvalidRequest, ShapeDegenerate
from continuous_learning.core.errors_ml import NoSuggestion, NothingToUndo
from continuous_learning.labeling.classes.review import ReviewOp
from continuous_learning.labeling.review import AnswerBlock
from continuous_learning.labeling.shapes.mask_answer import (
    PARTS_MAX,
    pieces_of,
    polygons_of,
    review_many_masks,
    review_mask,
    undo_masks,
)

STAMP = "2026-12-06T10:00:00+00:00"
SHAPE = (12, 12)


def pixels(top, left, bottom, right):
    mask = np.zeros(SHAPE, dtype=bool)
    mask[top:bottom, left:right] = True
    return mask


def suggestion(number, kind="mask", class_id="c1", level="likely", score=0.5):
    return {
        "id": f"s{number}",
        "kind": kind,
        "class": class_id,
        "png": f"masks/img/s{number}-abc.png",
        "bbox": [0.0, 0.0, 0.5, 0.5],
        "area": 0.25,
        "score": score,
        "level": level,
        "model": 2,
        "run": "j1",
    }


def block(*suggestions, absent=()):
    return AnswerBlock((), tuple(suggestions), (), tuple(absent), False)


def read(item):
    return pixels(0, 0, 6, 6)


def answer(current, op, batch=False, load=read):
    return review_mask(current, op, batch, STAMP, "img", load)


def test_an_accepted_mask_becomes_a_polygon_of_its_pixels_and_writes_no_file():
    result = answer(block(suggestion(1)), ReviewOp("s1", "accept"))
    (made,) = result.block.objects
    assert made["kind"] == "polygon" and "png" not in made and result.files == {}
    assert sorted(map(tuple, made["points"])) == [(0.0, 0.0), (0.0, 0.5), (0.5, 0.0), (0.5, 0.5)]
    assert made["from"]["png"] == "masks/img/s1-abc.png" and made["id"] == "o1"
    assert result.updated == {"by": "confirmed", "at": STAMP, "via": "accept", "suggestion": "s1"}


def test_the_ids_of_new_objects_follow_the_ones_the_label_has():
    current = AnswerBlock(({"id": "o1", "kind": "box"}, {"id": "o4", "kind": "mask"}), (suggestion(1),), ())
    result = answer(current, ReviewOp("s1", "accept"))
    assert [item["id"] for item in result.block.objects][-1] == "o5"


def test_an_edited_mask_becomes_a_polygon_of_the_edit_and_keeps_the_original_in_from():
    edited = pixels(2, 2, 5, 9)
    result = answer(block(suggestion(1)), ReviewOp("s1", "correct", mask=edited))
    (made,) = result.block.objects
    assert made["kind"] == "polygon" and made["from"]["png"] == "masks/img/s1-abc.png"
    assert made["source"] == "corrected"
    assert min(x for x, _ in made["points"]) == pytest.approx(2 / 12, abs=1e-6)


def test_a_part_too_complex_for_a_polygon_stays_a_mask_with_its_own_file():
    sieve = np.ones((100, 100), dtype=bool)
    for top in range(2, 98, 4):
        for left in range(2, 98, 4):
            sieve[top : top + 2, left : left + 2] = False  # 576 holes, over the 500 allowed
    assert polygons_of(sieve) is None
    result = answer(block(suggestion(1)), ReviewOp("s1", "correct", mask=sieve), load=lambda item: sieve)
    (made,) = result.block.objects
    (name,) = result.files
    assert made["kind"] == "mask" and made["png"] == f"masks/img/{name}"


def test_a_traced_polygon_keeps_its_hole():
    ring = wide(10, 10, 50, 50) & ~wide(20, 20, 30, 30)
    (made,) = polygons_of(ring)
    assert len(made["holes"]) == 1 and len(made["points"]) == 4


def test_an_accepted_mask_keeps_its_track_only_as_one_object():
    result = answer(block({**suggestion(1), "track": 3}), ReviewOp("s1", "accept"))
    assert result.block.objects[0]["track"] == 3
    mask = pixels(0, 0, 3, 3) | pixels(8, 8, 12, 12)
    split = answer(block({**suggestion(1), "track": 3}), ReviewOp("s1", "accept"), load=lambda item: mask)
    assert len(split.block.objects) == 2 and all("track" not in item for item in split.block.objects)


def test_a_region_with_two_parts_makes_two_objects_and_the_batch_marks_them():
    mask = pixels(0, 0, 3, 3) | pixels(8, 8, 12, 12)
    result = answer(
        block(suggestion(1, "region")), ReviewOp("s1", "accept"), batch=True, load=lambda item: mask
    )
    assert [item["id"] for item in result.block.objects] == ["o1", "o2"]
    assert {(item["kind"], item["via"]) for item in result.block.objects} == {("polygon", "batch")}
    assert result.files == {} and result.block.suggestions == ()


def wide(top, left, bottom, right):
    mask = np.zeros((100, 100), dtype=bool)
    mask[top:bottom, left:right] = True
    return mask


def large(top, left, bottom, right):
    mask = np.zeros((1000, 1000), dtype=bool)
    mask[top:bottom, left:right] = True
    return mask


def test_the_specks_an_eraser_cuts_off_a_region_are_not_objects():
    base = wide(10, 10, 50, 50)
    edited = base.copy()
    edited[:, 20:50] = False  # the stroke leaves a column of 4 pixels at the right edge of the region
    edited[10:14, 49] = True
    assert len(pieces_of(suggestion(1, "region"), None, lambda item: base)) == 1
    pieces = pieces_of(suggestion(1, "region"), edited, lambda item: base)
    assert [int(pixels.sum()) for _, pixels in pieces] == [int(edited[:, :20].sum())]


def test_two_real_halves_of_an_edited_region_stay_two_objects():
    base = wide(10, 10, 50, 50)
    edited = base.copy()
    edited[:, 29:31] = False
    assert len(pieces_of(suggestion(1, "region"), edited, lambda item: base)) == 2


def test_a_small_part_the_person_painted_or_the_model_gave_stays():
    base = wide(10, 10, 50, 50) | wide(80, 80, 82, 82)  # the model gave a small part of its own
    painted = base.copy()
    painted[60:62, 5:7] = True  # and the person painted another
    assert len(pieces_of(suggestion(1, "region"), painted, lambda item: base)) == 3


@pytest.mark.parametrize("kind", ["region", "mask"])
def test_an_edit_that_leaves_only_a_crumb_of_the_suggestion_leaves_no_object(kind):
    base = large(100, 100, 500, 500)
    edited = np.zeros_like(base)
    edited[100:106, 100:106] = True  # what is left after erasing almost all of it: 6 x 6 pixels of 1 000 000
    with pytest.raises(ShapeDegenerate):
        pieces_of(suggestion(1, kind), edited, lambda item: base)


def test_an_edit_that_leaves_only_crumbs_of_a_region_leaves_no_object():
    base = wide(10, 10, 50, 50)
    edited = np.zeros_like(base)
    edited[10:13, 10] = True
    edited[30:32, 40] = True
    with pytest.raises(ShapeDegenerate):
        pieces_of(suggestion(1, "region"), edited, lambda item: base)


def test_a_small_piece_the_person_painted_is_an_object_even_when_all_the_rest_was_erased():
    base = wide(10, 10, 50, 50)
    painted = np.zeros_like(base)
    painted[80:86, 80:86] = True  # outside the suggestion: drawn, not left over
    for kind in ("region", "mask"):
        pieces = pieces_of(suggestion(1, kind), painted, lambda item: base)
        assert [int(pixels.sum()) for _, pixels in pieces] == [36]


def test_a_correction_that_leaves_a_crumb_saves_nothing_and_keeps_the_suggestion():
    base = large(100, 100, 500, 500)
    edited = np.zeros_like(base)
    edited[100:106, 100:106] = True
    current = block(suggestion(1, "mask"))
    with pytest.raises(ShapeDegenerate):
        answer(current, ReviewOp("s1", "correct", mask=edited), load=lambda item: base)
    assert current.objects == () and len(current.suggestions) == 1


def test_the_parts_of_a_region_are_capped():
    stripes = np.zeros((2 * PARTS_MAX + 2, 3), dtype=bool)
    stripes[::2, :] = True
    with pytest.raises(InvalidRequest):
        pieces_of(suggestion(1, "region"), None, lambda item: stripes)


def test_a_reject_keeps_the_suggestion_with_its_time():
    result = answer(block(suggestion(1), suggestion(2)), ReviewOp("s1", "reject"))
    assert result.block.suggestions == (suggestion(2),)
    assert result.block.rejected_suggestions == ({**suggestion(1), "rejected_at": STAMP},)
    assert result.files == {}


def test_refused_answers():
    current = block(suggestion(1), suggestion(2, "box"), absent=["c9"])
    with pytest.raises(InvalidRequest):
        answer(current, ReviewOp("s1", "hug"))
    with pytest.raises(InvalidRequest):
        answer(current, ReviewOp("s1", "reject"), batch=True)
    with pytest.raises(NoSuggestion):
        answer(current, ReviewOp("s2", "accept"))  # a box is not a mask
    with pytest.raises(AbsentHasShapes):
        answer(current, ReviewOp("s1", "correct", "c9"))


def test_undo_of_an_accept_restores_the_suggestion_in_review_order():
    start = block(suggestion(1, level="uncertain"), suggestion(2))
    done = answer(start, ReviewOp("s1", "accept"))
    undone, updated = undo_masks(done.block, done.updated, STAMP)
    assert undone.objects == () and undone.suggestions == start.suggestions
    assert updated == {"by": "human", "at": STAMP, "via": "undo"}


def test_undo_refuses_what_is_not_an_answer_or_has_nothing_left_to_take_back():
    with pytest.raises(NothingToUndo):
        undo_masks(block(), None, STAMP)
    with pytest.raises(NothingToUndo):
        undo_masks(block(), {"via": "undo", "suggestion": "s1"}, STAMP)
    with pytest.raises(NothingToUndo):
        undo_masks(block(), {"via": "accept", "suggestion": "s1"}, STAMP)
    with pytest.raises(NothingToUndo):
        undo_masks(block(), {"via": "reject", "suggestion": "s1"}, STAMP)


def test_several_answers_are_one_write_with_the_ids_and_the_files_of_all():
    start = block(suggestion(1), suggestion(2, "region"))
    result = review_many_masks(
        start, [ReviewOp("s1", "accept"), ReviewOp("s2", "accept")], True, STAMP, "img", read
    )
    assert result.updated["suggestions"] == ["s1", "s2"] and len(result.block.objects) == 2
    undone, _ = undo_masks(result.block, result.updated, STAMP)
    assert undone.objects == () and {item["id"] for item in undone.suggestions} == {"s1", "s2"}
    with pytest.raises(InvalidRequest):
        review_many_masks(start, [], False, STAMP, "img", read)
    single = review_many_masks(start, [ReviewOp("s1", "reject")], False, STAMP, "img", read)
    assert "suggestions" not in single.updated


def check(number, class_id="c1", kind="mask"):
    return {**suggestion(number, kind, class_id), "check": True}


def test_accepting_a_check_takes_the_complete_mark_off_and_the_undo_puts_it_back():
    start = AnswerBlock((), (check(1),), (), (), True)
    done = answer(start, ReviewOp("s1", "accept"))
    assert done.block.complete is False and done.block.objects[0]["from"]["check"] is True
    assert done.updated["unmarked"] == {"complete": True, "absent": []}
    undone, _ = undo_masks(done.block, done.updated, STAMP)
    assert undone.complete is True and undone.objects == () and undone.suggestions == (check(1),)


def test_correcting_a_check_takes_off_the_absent_mark_of_the_class_it_gets_only():
    start = AnswerBlock((), (check(1, "c1"),), (), ("c2", "c3"), False)
    done = answer(start, ReviewOp("s1", "correct", "c2"))
    assert done.block.absent == ("c3",) and done.updated["unmarked"] == {"complete": False, "absent": ["c2"]}
    assert done.block.objects[0]["class"] == "c2"
    undone, _ = undo_masks(done.block, done.updated, STAMP)
    assert set(undone.absent) == {"c2", "c3"}


def test_rejecting_a_check_keeps_the_marks_and_the_flag():
    start = AnswerBlock((), (check(1),), (), ("c1",), True)
    done = answer(start, ReviewOp("s1", "reject"))
    assert done.block.complete is True and done.block.absent == ("c1",) and "unmarked" not in done.updated
    assert done.block.rejected_suggestions[0]["check"] is True


def test_a_batch_of_checks_keeps_every_mark_it_took_off_for_one_undo():
    start = AnswerBlock((), (check(1, "c1"), check(2, "c2", "region")), (), ("c1", "c2"), True)
    ops = [ReviewOp("s1", "accept"), ReviewOp("s2", "accept")]
    done = review_many_masks(start, ops, True, STAMP, "img", read)
    assert done.block.complete is False and done.block.absent == ()
    assert done.updated["unmarked"] == {"complete": True, "absent": ["c1", "c2"]}
    undone, _ = undo_masks(done.block, done.updated, STAMP)
    assert undone.complete is True and set(undone.absent) == {"c1", "c2"} and len(undone.suggestions) == 2
