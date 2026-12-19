import json

import numpy as np
import pytest

from continuous_learning.core.errors_labels import MaskInvalid
from continuous_learning.labeling.shapes.mask_pixels import decode_png, encode_png
from continuous_learning.labeling.shapes.mask_review import (
    KIND_MASK,
    KIND_REGION,
    MaskGuess,
    contradicting_masks,
    mask_suggestions,
    rejected_pixels,
    require_size,
    standing_mask_rejections,
    without_rejected_masks,
)


def block(top, left, bottom, right):
    pixels = np.zeros((30, 40), dtype=bool)
    pixels[top:bottom, left:right] = True
    return pixels


def guess(class_id="c1", mask=None, score=0.5, level="uncertain"):
    return MaskGuess(class_id, block(0, 0, 10, 10) if mask is None else mask, score, level)


def test_suggestions_are_ordered_uncertain_first_and_point_at_their_png_files():
    guesses = [
        guess("c1", block(0, 0, 10, 10), 0.9, "likely"),
        guess("c2", block(10, 10, 20, 30), 0.3, "uncertain"),
        guess("c1", block(0, 20, 5, 40), 0.6, "uncertain"),
        guess("c1", np.zeros((30, 40), dtype=bool), 0.99, "likely"),  # no pixel: left out
    ]
    suggestions, files = mask_suggestions(guesses, "img1", KIND_MASK, 4, "j1")
    assert [(item["id"], item["class"], item["level"]) for item in suggestions] == [
        ("s1", "c1", "uncertain"),
        ("s2", "c2", "uncertain"),
        ("s3", "c1", "likely"),
    ]
    first = suggestions[0]
    assert first["kind"] == "mask" and first["model"] == 4 and first["run"] == "j1"
    assert first["png"].startswith("masks/img1/s1-") and first["png"].rsplit("/", 1)[1] in files
    assert first["bbox"] == [0.5, 0.0, 0.5, round(1 / 6, 6)] and first["area"] == round(5 * 20 / 1200, 6)
    assert np.array_equal(decode_png(files[first["png"].rsplit("/", 1)[1]], 40, 30), block(0, 20, 5, 40))
    assert len(files) == 3


def test_the_same_pixels_give_the_same_file_names_and_a_score_stays_between_0_and_1():
    one, _ = mask_suggestions([guess(score=1.5)], "img1", KIND_REGION, 1, "j1")
    two, _ = mask_suggestions([guess(score=1.5)], "img1", KIND_REGION, 2, "j2")
    assert one[0]["png"] == two[0]["png"] and one[0]["score"] == 1.0 and one[0]["kind"] == "region"


def test_a_check_carries_its_flag_and_a_plain_suggestion_does_not():
    checks, _ = mask_suggestions([guess()], "img1", KIND_MASK, 1, "j1", check=True)
    plain, _ = mask_suggestions([guess()], "img1", KIND_MASK, 1, "j1")
    assert checks[0]["check"] is True and "check" not in plain[0]


def test_only_the_guesses_that_contradict_a_no_object_mark_are_kept():
    first, second = guess("c1"), guess("c2")
    empty = guess("c1", np.zeros((30, 40), dtype=bool))
    assert contradicting_masks([first, second, empty], True, ()) == [first, second]
    assert contradicting_masks([first, second], False, ("c2",)) == [second]
    assert contradicting_masks([first, second], False, ()) == []


def test_only_rejections_of_the_kind_that_were_not_forgotten_weigh():
    rejected = [
        {"kind": "mask", "class": "c1", "png": "a"},
        {"kind": "region", "class": "c1", "png": "b"},
        {"kind": "mask", "class": "c1", "png": "c", "forgotten_at": "2026-01-01"},
    ]
    assert standing_mask_rejections(rejected, "mask") == [rejected[0]]
    assert standing_mask_rejections(rejected, "region") == [rejected[1]]


def write_rejection(tmp_path, mask, class_id="c1", name="s1-aaaa.png"):
    folder = tmp_path / "masks" / "img1"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_bytes(encode_png(mask))
    return {"kind": "mask", "class": class_id, "png": f"masks/img1/{name}"}


def test_a_guess_that_repeats_a_rejection_is_left_out_until_it_is_forgotten(tmp_path):
    rejection = write_rejection(tmp_path, block(0, 0, 10, 10))
    same = guess("c1", block(0, 0, 10, 12))  # IoU 10/12
    other_class = guess("c2", block(0, 0, 10, 10))
    far = guess("c1", block(20, 20, 30, 30))
    found = without_rejected_masks([same, other_class, far], [rejection], "mask", tmp_path, "img1")
    assert [item is other_class or item is far for item in found] == [True, True] and len(found) == 2
    forgotten = {**rejection, "forgotten_at": "2026-01-01"}
    assert without_rejected_masks([same], [forgotten], "mask", tmp_path, "img1")[0] is same
    assert without_rejected_masks([], [rejection], "mask", tmp_path, "img1") == []


def test_a_rejection_whose_file_is_gone_or_not_a_mask_of_the_image_weighs_nothing(tmp_path):
    gone = {"kind": "mask", "class": "c1", "png": "masks/img1/s1-ffff.png"}
    outside = {"kind": "mask", "class": "c1", "png": "../x.png"}
    wrong = write_rejection(tmp_path, np.ones((5, 5), dtype=bool), name="s2-bbbb.png")
    assert rejected_pixels(tmp_path, "img1", gone, (40, 30)) is None
    assert rejected_pixels(tmp_path, "img1", outside, (40, 30)) is None
    assert rejected_pixels(tmp_path, "img1", wrong, (40, 30)) is None
    only = guess()
    assert without_rejected_masks([only], [gone, outside, wrong], "mask", tmp_path, "img1") == [only]


def test_a_score_that_is_not_a_number_is_stored_as_0():
    guesses = [guess(score=float("nan")), guess("c2", score=float("inf"))]
    suggestions, _ = mask_suggestions(guesses, "i", "mask", 1, "j")
    assert [item["score"] for item in suggestions] == [0.0, 0.0]
    assert json.loads(json.dumps(suggestions, allow_nan=False))


def test_require_size_refuses_a_mask_of_another_size():
    require_size([guess()], 40, 30)
    with pytest.raises(MaskInvalid) as error:
        require_size([guess(), guess(mask=np.zeros((30, 41), dtype=bool))], 40, 30)
    assert error.value.params == {"index": 1}
