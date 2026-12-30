from continuous_learning.core.errors import message
from continuous_learning.core.errors_ml import GroupsNotAvailable, ModelNotCurrent, NoVersionYet


def test_a_version_that_is_not_current_names_the_current_one_only_when_there_is_one():
    other = ModelNotCurrent(2, 3)
    assert (other.code, other.params) == ("model_not_current", {"model": 2, "current": 3})
    assert "m3" in message(other.code, other.params, "en")
    none = ModelNotCurrent(2, None, 4)
    assert (none.code, none.params) == ("no_current_version", {"model": 2, "newest": 4})
    for lang in ("pt", "en"):
        assert "m4" in message(none.code, none.params, lang)
    empty = NoVersionYet("detection")
    assert (empty.code, empty.params) == ("no_version_yet", {"type": "detection"})
    for lang in ("pt", "en"):
        assert "current first" not in message(empty.code, empty.params, lang)


def test_a_measure_that_cannot_be_split_names_the_version_in_both_languages():
    refused = GroupsNotAvailable(4, "size")
    assert (refused.code, refused.params) == ("groups_not_available", {"model": 4, "reason": "size"})
    for lang in ("pt", "en"):
        assert "m4" in message(refused.code, refused.params, lang)


def test_a_failed_model_says_which_file_has_the_details_in_both_languages():
    for lang in ("pt", "en"):
        text = message("worker_error", {"error": "AttributeError", "message": "x"}, lang)
        assert (
            "AttributeError" in text
            and "logs/app.log" in text
            and "x" not in text.replace("AttributeError", "")
        )
