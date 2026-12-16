"""Tests of versions.card_warnings."""

from continuous_learning.ml.versions.card_warnings import (
    card_warnings,
    kept_warnings,
    params_used,
    safe_value,
    shown_warnings,
    warning_fields,
)


def line(code, params, message="a message for the log"):
    """The fields of a ``warning`` line as ``Outcome.warnings`` keeps them."""
    return {"code": code, "message": message, "params": params}


def test_a_batch_halved_twice_is_one_warning_with_the_size_it_ended_with():
    lines = [
        line("batch_reduced", {"batch_size": 2, "asked": 4}),
        line("batch_reduced", {"batch_size": 1, "asked": 4}),
    ]
    assert kept_warnings(lines) == [
        {"code": "batch_reduced", "params": {"batch_size": 1, "asked": 4}, "count": 2}
    ]


def test_an_image_read_again_at_every_epoch_counts_once_and_its_id_is_not_kept():
    lines = [line("bad_image", {"image": image}) for _ in range(3) for image in ("a1", "b2")]
    assert kept_warnings(lines) == [{"code": "bad_image", "params": {}, "count": 2}]


def test_only_the_codes_meant_for_the_person_and_their_safe_params_are_kept():
    lines = [
        line("warm_start_skipped", {"reason": "classes", "folder": "C:/Users/x/models/m3"}),
        {"code": "worker_hiccup", "params": {"x": 1}, "message": "?", "fatal": False},  # a non-fatal error
        line("bank_sampled", {"kept": 500, "patches": 1200}),
        line("warm_start_skipped", {"reason": "C:/Users/x/models/m3"}),
        {"message": "no code"},
    ]
    kept = kept_warnings(lines)
    assert [item["code"] for item in kept] == ["warm_start_skipped", "bank_sampled"]
    assert kept[0] == {"code": "warm_start_skipped", "params": {}, "count": 2}  # a path is never a word
    assert kept[1]["params"] == {"kept": 500, "patches": 1200}
    assert "message" not in str(kept)


def test_the_card_keeps_the_count_of_every_line_and_the_warnings_kept():
    lines = [line("batch_reduced", {"batch_size": 2, "asked": 4}), line("worker_hiccup", {})]
    fields = warning_fields(lines)
    assert fields["warnings"] == 2 and [item["code"] for item in fields["warned"]] == ["batch_reduced"]
    assert warning_fields([]) == {"warnings": 0, "warned": []}


def test_a_value_is_safe_when_it_is_a_number_a_boolean_or_a_short_word():
    assert all(safe_value(value) for value in (2, 0.5, True, "classes", "unreadable"))
    assert not any(
        safe_value(value) for value in (float("nan"), float("inf"), "C:/x", "hf_ABC", "x" * 41, None, [1])
    )


def test_an_old_card_with_the_count_alone_reads_as_no_warning_kept():
    old = {"number": 1, "warnings": 1, "params": {"batch_size": 4}}
    assert card_warnings(old) == [] and shown_warnings(old) == {"warned": [], "params_used": {}}
    assert shown_warnings(None) == {"warned": [], "params_used": {}}


def test_a_card_is_read_back_as_written_and_a_damaged_entry_is_left_out():
    warned = [
        {"code": "batch_reduced", "params": {"batch_size": 2, "asked": 4, "path": "C:/x"}, "count": 1},
        {"code": ["not", "a", "word"]},
        {"code": "unknown_code", "params": {}, "count": 1},
        "batch_reduced",
        {"code": "bad_image", "params": None, "count": "3"},
    ]
    assert card_warnings({"warned": warned}) == [
        {"code": "batch_reduced", "params": {"batch_size": 2, "asked": 4}, "count": 1},
        {"code": "bad_image", "params": {}, "count": 1},
    ]
    assert card_warnings({"warned": "batch_reduced"}) == []


def test_the_batch_used_comes_from_the_warning_and_the_asked_one_stays_in_the_params():
    card = {
        "params": {"batch_size": 4, "epochs": 3},
        "warnings": 1,
        "warned": [{"code": "batch_reduced", "params": {"batch_size": 2, "asked": 4}, "count": 1}],
    }
    shown = shown_warnings(card)
    assert shown["params_used"] == {"batch_size": 2} and card["params"]["batch_size"] == 4
    assert params_used([{"code": "bad_image", "params": {}, "count": 1}]) == {}


def test_a_training_lengthened_to_its_minimum_keeps_the_epochs_asked_and_run():
    lines = [line("epochs_extended", {"asked": 2, "epochs": 60, "steps": 300}) for _ in range(2)]
    assert kept_warnings(lines) == [
        {"code": "epochs_extended", "params": {"asked": 2, "epochs": 60, "steps": 300}, "count": 1}
    ]
